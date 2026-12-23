from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.contracts import AISRecord, BoundingBox, SARScene, TimeWindow
from src.geo import pad_bbox
from src.ingestion.ais_client import (
    AIS_COLUMNS,
    AISProvider,
    GlobalFishingWatchProvider,
    SpireMaritimeProvider,
    ais_records,
    normalize_ais,
)
from src.ingestion.errors import DataUnavailableError, ProviderResponseError
from src.ingestion.mock_provider import SyntheticDataset
from tests.conftest import FakeApi

T = datetime(2026, 3, 15, 11, 52, tzinfo=UTC)
WINDOW = TimeWindow.around(T, timedelta(minutes=30), timedelta(minutes=30))


def _row(**changes: Any) -> dict[str, Any]:
    row = {"mmsi": "200000001", "timestamp_utc": "2026-03-15T11:52:00Z", "lat": -1.8, "lon": -92.2}
    return row | changes


# --- Normalisation ---


def test_normalized_table_has_exactly_the_contract_columns_and_types() -> None:
    raw = pd.DataFrame([_row(speed="12.5", course=359.9, flag="ecu", junk="x")])
    frame = normalize_ais(raw, "test", {"speed": "sog_knots", "course": "cog_deg"})
    assert tuple(frame.columns) == AIS_COLUMNS == tuple(AISRecord.model_fields)
    assert str(frame["timestamp_utc"].dtype) == "datetime64[us, UTC]"
    assert frame["sog_knots"].dtype == np.float64
    record = ais_records(frame)[0]
    assert (record.sog_knots, record.cog_deg, record.flag) == (12.5, 359.9, "ECU")
    assert record.vessel_length_m is None
    assert record.timestamp_utc == T


def test_ais_not_available_codes_become_missing() -> None:
    raw = pd.DataFrame([_row(sog_knots=102.3, cog_deg=360.0, vessel_length_m=0, flag="")])
    record = ais_records(normalize_ais(raw, "test"))[0]
    assert record.sog_knots is record.cog_deg is record.vessel_length_m is record.flag is None


def test_unusable_rows_are_dropped_and_the_rest_sorted() -> None:
    raw = pd.DataFrame(
        [
            _row(mmsi=200000002.0),  # float MMSI, as CSV readers produce
            _row(timestamp_utc="2026-03-15T06:50:00-05:00"),
            _row(),
            _row(),  # duplicate
            _row(mmsi="123"),
            _row(mmsi=None),
            _row(lat=91.0),  # AIS code for "no position"
            _row(lon=181.0),
            _row(lat=float("inf")),
            _row(timestamp_utc="not a time"),
        ]
    )
    frame = normalize_ais(raw, "test")
    assert list(frame["mmsi"]) == ["200000001", "200000001", "200000002"]
    assert list(frame["timestamp_utc"]) == [T - timedelta(minutes=2), T, T]


def test_mixed_timestamp_formats_and_naive_times_are_read_as_utc() -> None:
    raw = pd.DataFrame(
        [
            _row(timestamp_utc="2026-03-15 11:52"),
            _row(timestamp_utc="2026-03-15T11:52:00.250Z"),
        ]
    )
    times = list(normalize_ais(raw, "test")["timestamp_utc"])
    assert times == [T, T + timedelta(milliseconds=250)]


def test_empty_input_keeps_the_schema() -> None:
    frame = normalize_ais(pd.DataFrame(), "test")
    assert frame.empty
    assert tuple(frame.columns) == AIS_COLUMNS
    assert ais_records(frame) == []


# --- Time and area queries ---


class _Table(AISProvider):
    name = "table"

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.asked: tuple[BoundingBox, TimeWindow] | None = None

    def _fetch(self, bbox: BoundingBox, window: TimeWindow) -> pd.DataFrame:
        self.asked = (bbox, window)
        return normalize_ais(pd.DataFrame(self.rows), self.name)


def test_window_edges_are_inclusive(aoi: BoundingBox) -> None:
    offsets = [-1801, -1800, 0, 1800, 1801]
    provider = _Table([_row(timestamp_utc=T + timedelta(seconds=s)) for s in offsets])
    got = provider.fetch(aoi, WINDOW)["timestamp_utc"]
    assert [(t - T).total_seconds() for t in got] == [-1800, 0, 1800]


def test_records_with_uncertain_time_are_kept_when_they_overlap(aoi: BoundingBox) -> None:
    provider = _Table(
        [
            _row(timestamp_utc=T - timedelta(minutes=m), timestamp_uncertainty_s=1800)
            for m in (59, 61)
        ]
    )
    assert len(provider.fetch(aoi, WINDOW)) == 1


def test_scene_query_uses_t_sar_and_the_padded_area(dataset: SyntheticDataset) -> None:
    scene: SARScene = dataset.scene
    provider = _Table([_row()])
    provider.fetch_for_scene(scene)
    assert provider.asked is not None
    bbox, window = provider.asked
    assert scene.t_sar == scene.acquisition_start_utc + timedelta(seconds=12.5)
    assert window.start == scene.t_sar - timedelta(minutes=30)
    assert window.end == scene.t_sar + timedelta(minutes=30)
    assert bbox == pad_bbox(scene.bounds_wgs84, 10_000)

    provider.fetch_for_scene(scene, lookback=timedelta(hours=6))
    assert provider.asked[1].start == scene.t_sar - timedelta(hours=6)
    assert provider.asked[1].end == window.end


# --- Global Fishing Watch ---

NOW = datetime(2026, 4, 1, tzinfo=UTC)
GFW_ROW = {
    "date": "2026-03-15 11:00", "lat": -1.8, "lon": -92.2, "mmsi": "200000001", "flag": "ECU",
    "vesselType": "FISHING", "vesselId": "abc", "hours": 1, "shipName": "TEST",
}  # fmt: skip


def _gfw_handler(method: str, url: str, kwargs: dict[str, Any]) -> Any:
    if url.endswith("/4wings/report"):
        rows = [
            GFW_ROW,
            GFW_ROW | {"date": "2026-03-15 03:00", "vesselId": "elsewhen"},
            GFW_ROW | {"lat": 10.0, "mmsi": "200000002", "vesselId": "abc"},
        ]
        return 200, {"entries": [{"public-global-presence:v4.0": rows}], "nextOffset": None}
    assert url.endswith("/vessels")
    entry = {
        "registryInfo": [{"lengthM": None}, {"lengthM": 42.5}],
        "combinedSourcesInfo": [{"vesselId": "abc"}],
    }
    return 200, {"entries": [entry]}


def test_gfw_request_and_normalisation(aoi: BoundingBox) -> None:
    api = FakeApi(_gfw_handler)
    provider = GlobalFishingWatchProvider("tok", http=api.http, now=lambda: NOW)
    records = ais_records(provider.fetch(aoi, WINDOW))

    method, url, sent = api.calls[0]
    assert (method, url) == ("POST", "https://gateway.api.globalfishingwatch.org/v3/4wings/report")
    assert sent["headers"]["Authorization"] == "Bearer tok"
    assert sent["params"]["datasets[0]"] == "public-global-presence:latest"
    assert sent["params"]["temporal-resolution"] == "HOURLY"
    assert sent["params"]["date-range"] == "2026-03-15,2026-03-16"
    assert sent["json"]["geojson"]["coordinates"][0][0] == [-92.3, -1.9]
    assert api.calls[1][2]["params"]["ids[0]"] == "abc"
    assert "ids[1]" not in api.calls[1][2]["params"]  # no lookups for rows outside the window

    assert len(records) == 1
    record = records[0]
    assert record.timestamp_utc == datetime(2026, 3, 15, 11, 30, tzinfo=UTC)
    assert record.timestamp_uncertainty_s == 1800
    assert record.position_uncertainty_m == pytest.approx(1570, abs=10)
    assert record.sog_knots is None and record.cog_deg is None
    assert (record.vessel_length_m, record.vessel_type) == (42.5, "FISHING")


def test_gfw_refuses_dates_it_has_not_published_yet(aoi: BoundingBox) -> None:
    api = FakeApi(_gfw_handler)
    provider = GlobalFishingWatchProvider("tok", http=api.http, now=lambda: T + timedelta(days=2))
    with pytest.raises(DataUnavailableError, match="96 hours"):
        provider.fetch(aoi, WINDOW)
    assert api.calls == []


def test_gfw_lengths_are_optional_but_the_report_is_not(aoi: BoundingBox) -> None:
    def no_vessels(method: str, url: str, kwargs: dict[str, Any]) -> Any:
        return (403, {}) if url.endswith("/vessels") else _gfw_handler(method, url, kwargs)

    provider = GlobalFishingWatchProvider("tok", http=FakeApi(no_vessels).http, now=lambda: NOW)
    assert ais_records(provider.fetch(aoi, WINDOW))[0].vessel_length_m is None

    for body in ({"message": "odd"}, {"entries": [], "nextOffset": 100}):
        api = FakeApi(lambda *_, body=body: (200, body))
        provider = GlobalFishingWatchProvider("tok", http=api.http, now=lambda: NOW)
        with pytest.raises(ProviderResponseError):
            provider.fetch(aoi, WINDOW)


@pytest.mark.parametrize("entries", [[], [{"public-global-presence:v4.0": None}]])
def test_gfw_empty_sea_is_an_empty_table(aoi: BoundingBox, entries: list[Any]) -> None:
    api = FakeApi(lambda *_: (200, {"entries": entries}))
    provider = GlobalFishingWatchProvider("tok", http=api.http, now=lambda: NOW)
    assert provider.fetch(aoi, WINDOW).empty


# --- Spire ---


def _spire_page(mmsi: int, cursor: str | None) -> dict[str, Any]:
    node = {
        "staticData": {"mmsi": mmsi, "flag": "EC", "shipType": "FISHING",
                       "dimensions": {"length": 30}},
        "lastPositionUpdate": {"latitude": -1.8, "longitude": -92.2, "speed": 4.2,
                               "course": 81.0, "timestamp": "2026-03-15T11:50:00.000Z"},
    }  # fmt: skip
    info = {"hasNextPage": cursor is not None, "endCursor": cursor}
    return {"data": {"vessels": {"pageInfo": info, "nodes": [node]}}}


def test_spire_follows_pages_and_normalises(aoi: BoundingBox) -> None:
    def handler(method: str, url: str, kwargs: dict[str, Any]) -> Any:
        first = kwargs["json"]["variables"]["after"] is None
        return 200, _spire_page(200000001, "c1") if first else _spire_page(200000002, None)

    api = FakeApi(handler)
    provider = SpireMaritimeProvider("tok", http=api.http, now=lambda: T)
    records = ais_records(provider.fetch(aoi, WINDOW))
    assert [r.mmsi for r in records] == ["200000001", "200000002"]
    assert records[0].flag == "ECU"
    assert records[0].sog_knots == 4.2
    query = api.calls[0][2]["json"]["query"]
    assert "[-92.3, -1.9]" in query and '"2026-03-15T11:22:00Z"' in query


def test_spire_refuses_archived_scenes_and_graphql_errors(aoi: BoundingBox) -> None:
    api = FakeApi(lambda *_: (200, {"errors": [{"message": "bad"}], "data": {"vessels": None}}))
    with pytest.raises(DataUnavailableError, match="latest position"):
        SpireMaritimeProvider("tok", http=api.http, now=lambda: NOW).fetch(aoi, WINDOW)
    with pytest.raises(ProviderResponseError, match="bad"):
        SpireMaritimeProvider("tok", http=api.http, now=lambda: T).fetch(aoi, WINDOW)
