"""AIS providers and the normalisation every AIS source goes through."""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import pycountry

from src.config import Settings
from src.contracts import AISRecord, BoundingBox, SARScene, TimeWindow
from src.geo import geodesic_distance_m, pad_bbox
from src.ingestion.errors import (
    DataUnavailableError,
    IngestionError,
    ProviderResponseError,
)
from src.ingestion.http import HttpClient
from src.logging_setup import log_event

logger = logging.getLogger(__name__)

AIS_COLUMNS = tuple(AISRecord.model_fields)
_NUMERIC_COLUMNS = (
    "lat",
    "lon",
    "sog_knots",
    "cog_deg",
    "vessel_length_m",
    "position_uncertainty_m",
    "timestamp_uncertainty_s",
)
_TEXT_COLUMNS = ("mmsi", "flag", "vessel_type", "source")

DEFAULT_MARGIN_M = 10_000.0
DEFAULT_HALF_WINDOW = timedelta(minutes=30)


def normalize_ais(
    raw: pd.DataFrame, source: str, rename: Mapping[str, str] | None = None
) -> pd.DataFrame:
    """Turn a provider's table into the ``AISRecord`` schema, sorted by MMSI and time.

    Rows without a usable MMSI, time or position are dropped and counted in the log. AIS "not
    available" codes (speed 102.3, course 360) become missing values. Timestamps without an
    offset are read as UTC, as AIS defines them.
    """
    frame = raw.rename(columns=dict(rename or {})).reindex(columns=list(AIS_COLUMNS))
    frame = frame.reset_index(drop=True)
    frame["source"] = source

    for column in _TEXT_COLUMNS:
        text = frame[column].astype("string").str.strip()
        frame[column] = text.mask((text == "").fillna(False).astype(bool))
    for column in _NUMERIC_COLUMNS:
        numbers = pd.to_numeric(frame[column], errors="coerce").astype("float64")
        frame[column] = numbers.replace([np.inf, -np.inf], np.nan)
    frame["timestamp_utc"] = pd.to_datetime(
        frame["timestamp_utc"], utc=True, errors="coerce", format="ISO8601"
    ).astype("datetime64[us, UTC]")

    # CSV readers turn MMSIs into floats when any value in the column is missing.
    frame["mmsi"] = frame["mmsi"].str.replace(r"\.0$", "", regex=True)
    frame["flag"] = frame["flag"].str.upper()
    frame["flag"] = frame["flag"].where(_matches(frame["flag"], r"[A-Z]{3}"))
    frame["sog_knots"] = frame["sog_knots"].where(frame["sog_knots"].between(0, 102.2))
    frame["cog_deg"] = frame["cog_deg"].where(frame["cog_deg"].between(0, 360, inclusive="left"))
    frame["vessel_length_m"] = frame["vessel_length_m"].where(frame["vessel_length_m"] > 0)
    for column in ("position_uncertainty_m", "timestamp_uncertainty_s"):
        frame[column] = frame[column].fillna(0.0)

    bad_mmsi = ~_matches(frame["mmsi"], r"\d{9}")
    bad_time = frame["timestamp_utc"].isna()
    bad_position = ~(frame["lat"].between(-90, 90) & frame["lon"].between(-180, 180))
    kept = frame[~(bad_mmsi | bad_time | bad_position)]
    unique = kept.drop_duplicates(["mmsi", "timestamp_utc"])
    log_event(
        logger,
        logging.INFO,
        "ais_normalized",
        source=source,
        rows_in=len(frame),
        rows_out=len(unique),
        bad_mmsi=int(bad_mmsi.sum()),
        bad_time=int(bad_time.sum()),
        bad_position=int(bad_position.sum()),
        duplicates=len(kept) - len(unique),
    )
    return unique.sort_values(["mmsi", "timestamp_utc"], ignore_index=True)


def _matches(column: pd.Series[Any], pattern: str) -> pd.Series[bool]:
    return column.str.fullmatch(pattern).fillna(False).astype(bool)


def ais_records(frame: pd.DataFrame) -> list[AISRecord]:
    """Validate a normalised table row by row into ``AISRecord`` objects."""
    return [
        AISRecord.model_validate(
            {str(key): None if pd.isna(value) else value for key, value in row.items()}
        )
        for row in frame.to_dict("records")
    ]


class AISProvider(ABC):
    """Source of AIS positions.

    Subclasses implement :meth:`_fetch`. It may return more than was asked for, and must raise
    an ``IngestionError`` when it cannot answer, never return an empty table.
    """

    name: str

    @abstractmethod
    def _fetch(self, bbox: BoundingBox, window: TimeWindow) -> pd.DataFrame:
        """Return normalised positions covering at least ``bbox`` and ``window``."""

    def fetch(self, bbox: BoundingBox, window: TimeWindow) -> pd.DataFrame:
        """Positions inside ``bbox`` and ``window``, both inclusive.

        A record whose time is only known to within ``timestamp_uncertainty_s`` is kept when
        any part of that interval overlaps the window.
        """
        frame = self._fetch(bbox, window)
        slack = pd.to_timedelta(frame["timestamp_uncertainty_s"], unit="s")
        inside = (
            frame["lat"].between(bbox.south, bbox.north)
            & frame["lon"].between(bbox.west, bbox.east)
            & (frame["timestamp_utc"] + slack >= window.start)
            & (frame["timestamp_utc"] - slack <= window.end)
        )
        result = frame[inside].reset_index(drop=True)
        log_event(
            logger,
            logging.INFO,
            "ais_fetched",
            provider=self.name,
            window_start=window.start.isoformat(),
            window_end=window.end.isoformat(),
            records=len(result),
            vessels=int(result["mmsi"].nunique()),
        )
        return result

    def fetch_for_scene(
        self,
        scene: SARScene,
        aoi: BoundingBox | None = None,
        margin_m: float = DEFAULT_MARGIN_M,
        half_window: timedelta = DEFAULT_HALF_WINDOW,
        lookback: timedelta | None = None,
    ) -> pd.DataFrame:
        """Positions around a radar pass: the AOI plus a margin, ``t_SAR`` ± ``half_window``.

        ``lookback`` starts the window earlier. A vessel that went silent more than
        ``half_window`` before the pass can only be found with it.
        """
        before = max(half_window, lookback or half_window)
        window = TimeWindow.around(scene.t_sar, before=before, after=half_window)
        return self.fetch(pad_bbox(aoi or scene.bounds_wgs84, margin_m), window)


def _utc_now() -> datetime:
    return datetime.now(UTC)


class GlobalFishingWatchProvider(AISProvider):
    """Hourly gridded AIS presence from the Global Fishing Watch API v3.

    The public API does not serve raw AIS pings. Its closest product, ``public-global-presence``
    in the 4Wings report, gives one position per vessel per hour, snapped to a 0.01 degree cell,
    without speed or course, and about 96 hours late. Records therefore carry the real
    uncertainty (up to a cell diagonal, about 1.6 km, and half an hour) and have no SOG or COG.
    """

    name = "gfw"

    DATASET = "public-global-presence:latest"
    IDENTITY_DATASET = "public-global-vessel-identity:latest"
    CELL_DEG = 0.01
    LATENCY = timedelta(hours=96)
    _IDENTITY_BATCH = 20

    def __init__(
        self,
        token: str,
        base_url: str = "https://gateway.api.globalfishingwatch.org/v3",
        http: HttpClient | None = None,
        with_lengths: bool = True,
        now: Callable[[], datetime] = _utc_now,
    ) -> None:
        self._headers = {"Authorization": f"Bearer {token}"}
        self._base_url = base_url.rstrip("/")
        self._http = http or HttpClient()
        self._with_lengths = with_lengths
        self._now = now

    @classmethod
    def from_settings(cls, settings: Settings) -> GlobalFishingWatchProvider:
        return cls(settings.require("gfw_api_token"), settings.gfw_base_url)

    def _fetch(self, bbox: BoundingBox, window: TimeWindow) -> pd.DataFrame:
        available_until = self._now() - self.LATENCY
        if window.end > available_until:
            raise DataUnavailableError(
                "Global Fishing Watch publishes AIS presence about 96 hours late. The window ends "
                f"{window.end:%Y-%m-%d %H:%M} UTC and data is available until about "
                f"{available_until:%Y-%m-%d %H:%M} UTC."
            )
        # The day after is requested too, because the docs don't say if the end is inclusive.
        last_day = window.end.date() + timedelta(days=1)
        body = self._http.request_json(
            "POST",
            f"{self._base_url}/4wings/report",
            headers=self._headers,
            params={
                "spatial-resolution": "HIGH",
                "temporal-resolution": "HOURLY",
                "group-by": "VESSEL_ID",
                "datasets[0]": self.DATASET,
                "date-range": f"{window.start.date()},{last_day}",
                "format": "JSON",
            },
            json={"geojson": bbox.to_geojson()},
        )
        rows = _report_rows(body)
        if not rows:
            return normalize_ais(pd.DataFrame(), self.name)

        raw = pd.DataFrame(rows).reindex(
            columns=["date", "lat", "lon", "mmsi", "flag", "vesselType", "vesselId"]
        )
        # "2022-01-13 04:00" labels the hour that starts then, so centre it on its midpoint.
        hour = pd.to_datetime(raw["date"], utc=True, errors="coerce", format="ISO8601")
        raw["timestamp_utc"] = hour + pd.Timedelta(minutes=30)
        raw["timestamp_uncertainty_s"] = 1800.0
        # A full diagonal holds whether the API reports the cell's centre or its corner.
        lat, lon = bbox.centroid
        raw["position_uncertainty_m"] = geodesic_distance_m(
            (lat, lon), (lat + self.CELL_DEG, lon + self.CELL_DEG)
        )
        if self._with_lengths:
            midpoints = raw["timestamp_utc"]
            half_hour = pd.Timedelta(minutes=30)
            in_window = (midpoints + half_hour >= window.start) & (
                midpoints - half_hour <= window.end
            )
            ids = sorted(raw.loc[in_window, "vesselId"].dropna().astype(str).unique())
            raw["vessel_length_m"] = raw["vesselId"].map(self._lengths(ids))
        return normalize_ais(raw, self.name, {"vesselType": "vessel_type"})

    def _lengths(self, vessel_ids: Sequence[str]) -> dict[str, float]:
        """Registered lengths by vessel ID. Optional detail, so failures only log a warning."""
        lengths: dict[str, float] = {}
        for start in range(0, len(vessel_ids), self._IDENTITY_BATCH):
            batch = vessel_ids[start : start + self._IDENTITY_BATCH]
            params = {"datasets[0]": self.IDENTITY_DATASET}
            params.update({f"ids[{index}]": value for index, value in enumerate(batch)})
            try:
                body = self._http.request_json(
                    "GET", f"{self._base_url}/vessels", headers=self._headers, params=params
                )
            except IngestionError as error:
                log_event(logger, logging.WARNING, "gfw_lengths_unavailable", error=str(error))
                break
            for entry in body.get("entries") or []:
                registry = entry.get("registryInfo") or []
                length = next((r["lengthM"] for r in registry if r.get("lengthM")), None)
                if length is None:
                    continue
                for identity in entry.get("combinedSourcesInfo") or []:
                    if identity.get("vesselId") in batch:
                        lengths[identity["vesselId"]] = float(length)
        return lengths


def _report_rows(body: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten ``{"entries": [{"<dataset>:<version>": [row, ...]}]}``."""
    entries = body.get("entries")
    if not isinstance(entries, list):
        raise ProviderResponseError("GFW report has no 'entries' list")
    if body.get("nextOffset") is not None:
        raise ProviderResponseError(
            "GFW report is incomplete (nextOffset is set); use a smaller AOI"
        )
    return [row for entry in entries for rows in entry.values() for row in rows or []]


_SPIRE_QUERY = """
query GhostFleetVessels($after: String) {
  vessels(
    first: 1000
    after: $after
    areaOfInterest: { polygon: { type: "Polygon", coordinates: %(coordinates)s } }
    lastPositionUpdate: { startTime: "%(start)s" }
  ) {
    pageInfo { endCursor hasNextPage }
    nodes {
      staticData { mmsi flag shipType dimensions { length } }
      lastPositionUpdate { latitude longitude speed course timestamp }
    }
  }
}
"""


class SpireMaritimeProvider(AISProvider):
    """Latest vessel positions from Spire Maritime 2.0, now run by Kpler.

    Kpler is discontinuing this API. It only knows each vessel's most recent position, so it
    answers for a radar pass while the window around that pass is still open and never for
    archived scenes.
    """

    name = "spire"

    def __init__(
        self,
        token: str,
        url: str = "https://api.sml.kpler.com/graphql",
        http: HttpClient | None = None,
        now: Callable[[], datetime] = _utc_now,
    ) -> None:
        self._headers = {"Authorization": f"Bearer {token}"}
        self._url = url
        self._http = http or HttpClient()
        self._now = now

    @classmethod
    def from_settings(cls, settings: Settings) -> SpireMaritimeProvider:
        return cls(settings.require("spire_api_token"), settings.spire_graphql_url)

    def _fetch(self, bbox: BoundingBox, window: TimeWindow) -> pd.DataFrame:
        now = self._now()
        if not window.start <= now <= window.end:
            raise DataUnavailableError(
                "Spire's vessels query only returns each vessel's latest position, so it must be "
                f"called between {window.start:%Y-%m-%d %H:%M} and {window.end:%Y-%m-%d %H:%M} UTC."
            )
        query = _SPIRE_QUERY % {
            "coordinates": json.dumps(bbox.to_geojson()["coordinates"]),
            "start": f"{window.start:%Y-%m-%dT%H:%M:%SZ}",
        }
        cursor: str | None = None
        rows: list[dict[str, Any]] = []
        while True:
            page = self._page(query, cursor)
            rows.extend(_spire_row(node) for node in page.get("nodes") or [])
            info = page.get("pageInfo") or {}
            if not info.get("hasNextPage"):
                break
            next_cursor = info.get("endCursor")
            if not next_cursor or next_cursor == cursor:
                raise ProviderResponseError("Spire pagination did not advance")
            cursor = next_cursor
        return normalize_ais(pd.DataFrame(rows), self.name)

    def _page(self, query: str, cursor: str | None) -> dict[str, Any]:
        body = self._http.request_json(
            "POST",
            self._url,
            headers=self._headers,
            json={"query": query, "variables": {"after": cursor}},
        )
        # GraphQL reports errors with HTTP 200, sometimes next to partial data.
        if body.get("errors"):
            raise ProviderResponseError(f"Spire returned errors: {str(body['errors'])[:300]}")
        page = (body.get("data") or {}).get("vessels")
        if not isinstance(page, dict):
            raise ProviderResponseError("Spire response has no data.vessels object")
        return page


def _alpha3(alpha2: str | None) -> str | None:
    """Spire uses two-letter country codes. The AIS schema uses three-letter ones."""
    country = pycountry.countries.get(alpha_2=alpha2.upper()) if alpha2 else None
    return country.alpha_3 if country else None


def _spire_row(node: dict[str, Any]) -> dict[str, Any]:
    static = node.get("staticData") or {}
    position = node.get("lastPositionUpdate") or {}
    return {
        "mmsi": static.get("mmsi"),
        "timestamp_utc": position.get("timestamp"),
        "lat": position.get("latitude"),
        "lon": position.get("longitude"),
        "sog_knots": position.get("speed"),
        "cog_deg": position.get("course"),
        "vessel_length_m": (static.get("dimensions") or {}).get("length"),
        "flag": _alpha3(static.get("flag")),
        "vessel_type": static.get("shipType"),
    }
