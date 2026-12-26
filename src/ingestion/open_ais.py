"""Free raw AIS from public archives: Denmark (DMA) and the United States (NOAA).

Both publish one large file per UTC day. A file is downloaded once into ``download_dir`` and
kept, so that other scenes from that day can use it. Expect 150 to 650 MB per day.

Both archives come from receivers on land, so reception fades with distance from the coast,
typically beyond about 40 nautical miles. A ship heard by nobody out there is not a ghost.
"""

from __future__ import annotations

import logging
import zipfile
from abc import abstractmethod
from collections.abc import Iterator
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from src.contracts import BoundingBox, TimeWindow
from src.ingestion.ais_client import AISProvider, normalize_ais
from src.ingestion.errors import (
    DataUnavailableError,
    ProviderRequestError,
    ProviderResponseError,
)
from src.ingestion.http import HttpClient
from src.logging_setup import log_event

logger = logging.getLogger(__name__)


SHORE_BASED_SOURCES = frozenset({"dma", "noaa"})
"""Sources that only hear ships within about ``SHORE_RECEPTION_M`` of the coast."""
SHORE_RECEPTION_M = 74_000.0


class DailyArchiveProvider(AISProvider):
    """Reads archives that publish one file per UTC day."""

    COVERAGE: ClassVar[tuple[BoundingBox, ...]]
    """Areas the archive has reliable reception in, away from the open ocean."""
    COLUMNS: ClassVar[dict[str, str]]
    """Archive column name to ``AISRecord`` field."""
    _CHUNK_ROWS = 1_000_000
    _MIN_OUTAGE_S = 900.0
    _MIN_EXPECTED = 100.0
    """Fewer missing positions than this could be chance in a quiet area."""

    def __init__(self, download_dir: Path, http: HttpClient | None = None) -> None:
        self._download_dir = download_dir
        self._http = http or HttpClient()

    @abstractmethod
    def url(self, day: date) -> str:
        """Address of one day's file. Raises DataUnavailableError for days never published."""

    @abstractmethod
    def _read(self, path: Path) -> Iterator[pd.DataFrame]:
        """Yield a file in chunks, with ``AISRecord`` column names and ships only."""

    def _fetch(self, bbox: BoundingBox, window: TimeWindow) -> pd.DataFrame:
        if not any(area.contains(bbox) for area in self.COVERAGE):
            areas = "; ".join(str(area.as_tuple()) for area in self.COVERAGE)
            raise DataUnavailableError(
                f"{self.name} has no reliable reception in all of {bbox.as_tuple()}. "
                f"It covers (west, south, east, north): {areas}"
            )
        days = (window.end.date() - window.start.date()).days + 1
        dates = [window.start.date() + timedelta(days=offset) for offset in range(days)]
        parts = [self._day(day, bbox) for day in dates]
        raw = pd.concat(parts, ignore_index=True)
        if raw.empty:
            raise DataUnavailableError(
                f"{self.name} heard no ship at all in {bbox.as_tuple()} on {dates[0]} to "
                f"{dates[-1]}, so the area is probably out of reception"
            )
        # Ships send their type and length separately from positions, so early rows lack them.
        for column in ("vessel_type", "vessel_length_m"):
            by_ship = raw.groupby("mmsi")[column]
            raw[column] = by_ship.ffill().fillna(by_ship.bfill())
        frame = normalize_ais(raw, self.name)
        self._refuse_outages(frame["timestamp_utc"], window, days)
        return frame

    def _refuse_outages(self, heard: pd.Series[Any], window: TimeWindow, days: int) -> None:
        """Raise if the archive went quiet in ``window`` while it is busy the rest of the time.

        The US archive has such holes: on 25 March 2021 it has no ship near Los Angeles for more
        than seven hours. Every ship in a radar image from then would look like a ghost.
        """
        inside = heard[heard.between(window.start, window.end)].sort_values()
        edges = pd.DatetimeIndex([window.start, *inside, window.end])
        quiet = (edges[1:] - edges[:-1]).total_seconds().to_numpy()
        longest = int(np.argmax(quiet))
        expected = len(heard) / (days * 86_400) * quiet[longest]
        if expected >= self._MIN_EXPECTED and quiet[longest] >= self._MIN_OUTAGE_S:
            raise DataUnavailableError(
                f"{self.name} has a hole from {edges[longest]:%Y-%m-%d %H:%M} to "
                f"{edges[longest + 1]:%H:%M} UTC: about {expected:.0f} positions are missing in "
                "this area. Every ship would look like a ghost, so use another date or a window "
                "that avoids it."
            )

    def _day(self, day: date, bbox: BoundingBox) -> pd.DataFrame:
        path = self._download(day)
        rows_read = 0
        kept = []
        try:
            with closing(self._read(path)) as chunks:  # type: ignore[type-var]
                for chunk in chunks:
                    rows_read += len(chunk)
                    inside = chunk["lat"].between(bbox.south, bbox.north) & chunk["lon"].between(
                        bbox.west, bbox.east
                    )
                    kept.append(chunk[inside])
        except (ValueError, KeyError, zipfile.BadZipFile) as error:
            raise ProviderResponseError(f"{path} is not in the expected format: {error}") from error
        if rows_read == 0:
            raise ProviderResponseError(f"{path} contains no ship positions")
        frame = pd.concat(kept, ignore_index=True)
        log_event(
            logger,
            logging.INFO,
            "ais_archive_read",
            file=path.name,
            rows=rows_read,
            kept=len(frame),
        )
        return frame

    def _download(self, day: date) -> Path:
        url = self.url(day)
        path = self._download_dir / url.rsplit("/", 1)[1]
        if path.is_file():
            return path
        log_event(logger, logging.INFO, "ais_archive_download", url=url)
        try:
            self._http.download(url, path)
        except ProviderRequestError as error:
            if error.status_code == 404:
                raise DataUnavailableError(f"{self.name} has not published {day}: {url}") from error
            raise
        return path


class DanishAISProvider(DailyArchiveProvider):
    """Danish Maritime Authority archive: Danish waters, published about three days late."""

    name = "dma"

    COVERAGE = (BoundingBox(west=7.0, south=54.0, east=16.0, north=58.0),)
    COLUMNS: ClassVar[dict[str, str]] = {
        "MMSI": "mmsi",
        "# Timestamp": "timestamp_utc",
        "Latitude": "lat",
        "Longitude": "lon",
        "SOG": "sog_knots",
        "COG": "cog_deg",
        "Length": "vessel_length_m",
        "Ship type": "vessel_type",
    }
    # The AIS transmitters carried by ships. The rest are base stations, buoys and aircraft.
    _SHIPS = ("Class A", "Class B")
    _BUCKET = "https://s3.eu-central-1.amazonaws.com/aisdata.ais.dk"
    _FIRST_DAILY = date(2024, 3, 1)
    _FIRST_AT_ROOT = date(2025, 2, 27)

    def url(self, day: date) -> str:
        if day < self._FIRST_DAILY:
            raise DataUnavailableError(
                f"the Danish archive has daily files from {self._FIRST_DAILY}, not for {day}"
            )
        folder = "" if day >= self._FIRST_AT_ROOT else f"{day.year}/"
        return f"{self._BUCKET}/{folder}aisdk-{day}.zip"

    def _read(self, path: Path) -> Iterator[pd.DataFrame]:
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if not name.endswith(".csv"):
                    continue
                with archive.open(name) as file:
                    for chunk in pd.read_csv(
                        file,
                        usecols=["Type of mobile", *self.COLUMNS],
                        dtype={"MMSI": "string"},
                        chunksize=self._CHUNK_ROWS,
                    ):
                        ships = chunk[chunk["Type of mobile"].isin(self._SHIPS)]
                        frame = ships.rename(columns=self.COLUMNS)[list(self.COLUMNS.values())]
                        frame["timestamp_utc"] = pd.to_datetime(
                            frame["timestamp_utc"], format="%d/%m/%Y %H:%M:%S", utc=True
                        )
                        kind = frame["vessel_type"].astype("string").str.upper()
                        frame["vessel_type"] = kind.mask(kind == "UNDEFINED")
                        yield frame


class NoaaAISProvider(DailyArchiveProvider):
    """NOAA Marine Cadastre archive: US coastal waters from 2015, thinned to one ping a minute.

    Published in batches, months after the fact. Alaska is not included.
    """

    name = "noaa"

    COVERAGE = (
        BoundingBox(west=-98.0, south=24.0, east=-66.0, north=45.5),  # Gulf and Atlantic
        BoundingBox(west=-126.5, south=32.0, east=-117.0, north=49.0),  # Pacific
        BoundingBox(west=-93.0, south=41.0, east=-76.0, north=49.0),  # Great Lakes
        BoundingBox(west=-161.0, south=18.5, east=-154.0, north=22.5),  # Hawaii
        BoundingBox(west=-68.0, south=17.5, east=-64.5, north=19.0),  # Puerto Rico, USVI
    )
    COLUMNS: ClassVar[dict[str, str]] = {
        "mmsi": "mmsi",
        "base_date_time": "timestamp_utc",
        "latitude": "lat",
        "longitude": "lon",
        "sog": "sog_knots",
        "cog": "cog_deg",
        "length": "vessel_length_m",
        "vessel_type": "vessel_type",
    }
    _ROOT = "https://noaaocm.blob.core.windows.net/ais/csv2"
    _FIRST_YEAR = 2015

    def url(self, day: date) -> str:
        if day.year < self._FIRST_YEAR:
            raise DataUnavailableError(
                f"NOAA files before {self._FIRST_YEAR} use an older format that is not supported"
            )
        return f"{self._ROOT}/csv{day.year}/ais-{day}.csv.zst"

    def _read(self, path: Path) -> Iterator[pd.DataFrame]:
        with pd.read_csv(
            path,
            compression="zstd",
            usecols=list(self.COLUMNS),
            dtype={"mmsi": "string"},
            chunksize=self._CHUNK_ROWS,
        ) as reader:
            for chunk in reader:
                frame = chunk.rename(columns=self.COLUMNS)
                frame["vessel_type"] = frame["vessel_type"].map(ship_type_name).astype("string")
                yield frame


_SHIP_TYPES = {
    30: "FISHING", 31: "TOWING", 32: "TOWING LONG/WIDE", 33: "DREDGING", 34: "DIVING",
    35: "MILITARY", 36: "SAILING", 37: "PLEASURE", 50: "PILOT", 51: "SAR", 52: "TUG",
    53: "PORT TENDER", 54: "ANTI-POLLUTION", 55: "LAW ENFORCEMENT", 58: "MEDICAL",
}  # fmt: skip
_SHIP_TYPE_GROUPS = {2: "WIG", 4: "HSC", 6: "PASSENGER", 7: "CARGO", 8: "TANKER", 9: "OTHER"}


def ship_type_name(code: Any) -> str | None:
    """Name of an AIS ship type code (ITU-R M.1371), spelled as in the Danish archive."""
    if pd.isna(code):
        return None
    number = int(code)
    return _SHIP_TYPES.get(number) or _SHIP_TYPE_GROUPS.get(number // 10)
