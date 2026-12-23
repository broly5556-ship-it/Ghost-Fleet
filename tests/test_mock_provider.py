import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
import shapely
from shapely.geometry import Point, shape

from src.contracts import BoundingBox, MatchCategory, OrbitDirection, TimeWindow
from src.geo import geodesic_distance_m, latlon_to_pixel, project
from src.ingestion.ais_client import AISProvider, normalize_ais
from src.ingestion.errors import DataUnavailableError
from src.ingestion.mock_provider import (
    ReplayAISProvider,
    ReplaySARProvider,
    SyntheticDataset,
    generate_synthetic_dataset,
)


def test_same_seed_gives_the_same_dataset(dataset: SyntheticDataset, tmp_path: Path) -> None:
    again = generate_synthetic_dataset(tmp_path / "again")
    other = generate_synthetic_dataset(tmp_path / "other", seed=8)
    assert again.truth == dataset.truth
    assert again.ais_path.read_bytes() == dataset.ais_path.read_bytes()
    assert other.ais_path.read_bytes() != dataset.ais_path.read_bytes()
    with rasterio.open(again.scene.raster_path) as a, rasterio.open(dataset.scene.raster_path) as b:
        np.testing.assert_array_equal(a.read(), b.read())


def test_dataset_contains_every_requested_scenario(dataset: SyntheticDataset) -> None:
    categories = [vessel.expected_category for vessel in dataset.truth.vessels]
    assert categories.count(MatchCategory.MATCHED_LEGAL) == 7
    assert categories.count(MatchCategory.SUSPECTED_GHOST) == 3
    assert categories.count(MatchCategory.DARK_EVENT_CORROBORATED) == 1
    assert categories.count(MatchCategory.AIS_ONLY) == 1
    assert {target.kind for target in dataset.truth.clutter} == {"building", "dock", "rock"}


def test_every_hull_is_bright_where_the_truth_says(dataset: SyntheticDataset) -> None:
    with rasterio.open(dataset.scene.raster_path) as raster:
        vv = raster.read(1)
    sea = np.median(vv[1000:, :])
    for vessel in dataset.truth.vessels:
        if not vessel.in_scene:
            continue
        assert vessel.apparent_row is not None and vessel.apparent_col is not None
        row, col = int(vessel.apparent_row), int(vessel.apparent_col)
        peak = vv[row - 1 : row + 2, col - 1 : col + 2].max()
        assert peak > 15 * sea, vessel.name
    # There is nothing else as bright in the open sea.
    bright = np.argwhere(vv[800:, :] > 15 * sea) + np.array([800, 0])
    hulls = np.array(
        [(v.apparent_row, v.apparent_col) for v in dataset.truth.vessels if v.in_scene]
    )
    nearest = np.linalg.norm(bright[:, None] - hulls[None], axis=2).min(axis=1)
    assert nearest.max() < 15


def test_moving_hulls_are_drawn_away_from_their_true_position(dataset: SyntheticDataset) -> None:
    for vessel in dataset.truth.vessels:
        if vessel.apparent_lat is None or vessel.apparent_lon is None:
            continue
        offset = geodesic_distance_m(
            (vessel.lat, vessel.lon), (vessel.apparent_lat, vessel.apparent_lon)
        )
        assert offset == pytest.approx(abs(vessel.azimuth_shift_m), abs=0.01)
    shifts = {vessel.name: vessel.azimuth_shift_m for vessel in dataset.truth.vessels}
    assert shifts["anchored-cargo"] == 0
    assert abs(shifts["fast-reefer"]) > 500


def test_vessels_are_at_sea_and_clutter_is_within_the_coastal_buffer(
    dataset: SyntheticDataset,
) -> None:
    crs = dataset.scene.crs
    geometry = json.loads(dataset.land_path.read_text())["features"][0]["geometry"]
    land = shapely.transform(
        shape(geometry), lambda points: np.array([project(lat, lon, crs) for lon, lat in points])
    )
    for target in dataset.truth.clutter:
        assert land.distance(Point(project(target.lat, target.lon, crs))) < 150, target.kind
    for vessel in dataset.truth.vessels:
        assert land.distance(Point(project(vessel.lat, vessel.lon, crs))) > 2000, vessel.name


def _query(dataset: SyntheticDataset, lookback: timedelta | None = None) -> pd.DataFrame:
    return ReplayAISProvider(dataset.directory).fetch_for_scene(dataset.scene, lookback=lookback)


def test_standard_window_has_the_expected_vessels(dataset: SyntheticDataset) -> None:
    frame = _query(dataset)
    by_name = {vessel.name: vessel.mmsi for vessel in dataset.truth.vessels}
    minutes = (frame["timestamp_utc"] - dataset.scene.t_sar).dt.total_seconds() / 60
    assert minutes.abs().max() <= 30
    # The lagged ship's newest ping is 10 minutes old, and the dark vessel is not there at all.
    assert minutes[frame["mmsi"] == by_name["fast-reefer"]].max() == pytest.approx(-10)
    assert by_name["went-dark"] not in set(frame["mmsi"])
    assert set(frame["mmsi"]) == {
        vessel.mmsi
        for vessel in dataset.truth.vessels
        if vessel.mmsi and vessel.name != "went-dark"
    }


def test_lookback_finds_the_vessel_that_went_dark(dataset: SyntheticDataset) -> None:
    frame = _query(dataset, lookback=timedelta(hours=6))
    dark = next(vessel for vessel in dataset.truth.vessels if vessel.name == "went-dark")
    pings = frame[frame["mmsi"] == dark.mmsi]
    assert dataset.scene.t_sar - pings["timestamp_utc"].max() == timedelta(hours=3)


def test_margin_catches_a_ship_that_was_outside_the_image(dataset: SyntheticDataset) -> None:
    provider, scene = ReplayAISProvider(dataset.directory), dataset.scene
    ship = next(vessel for vessel in dataset.truth.vessels if vessel.name == "edge-arrival")
    with_margin = provider.fetch_for_scene(scene)
    without = provider.fetch_for_scene(scene, margin_m=0)
    pings = with_margin[with_margin["mmsi"] == ship.mmsi]
    assert len(pings) == 3
    assert all(latlon_to_pixel(scene, p.lat, p.lon)[1] < 0 for p in pings.itertuples())
    assert ship.mmsi not in set(without["mmsi"])


def test_replay_refuses_what_it_does_not_cover(
    dataset: SyntheticDataset, tmp_path: Path, aoi: BoundingBox
) -> None:
    with pytest.raises(DataUnavailableError):
        _query(dataset, lookback=timedelta(days=2))
    with pytest.raises(DataUnavailableError):
        ReplaySARProvider(tmp_path).fetch_scenes(
            aoi, TimeWindow(start=dataset.scene.t_sar, end=dataset.scene.t_sar)
        )


def test_replay_sar_filters_by_time_area_and_orbit(dataset: SyntheticDataset) -> None:
    provider, scene = ReplaySARProvider(dataset.directory), dataset.scene
    day = TimeWindow.around(scene.t_sar, timedelta(days=1), timedelta(days=1))
    area = scene.bounds_wgs84
    assert provider.fetch_scenes(area, day) == [scene]
    assert provider.fetch_scenes(area, day, OrbitDirection.ASCENDING) == []
    assert provider.fetch_scenes(BoundingBox(west=0, south=0, east=1, north=1), day) == []
    past = TimeWindow(start=day.start - timedelta(days=9), end=day.start)
    assert provider.fetch_scenes(area, past) == []


def test_live_answers_are_cached_even_when_empty(aoi: BoundingBox, tmp_path: Path) -> None:
    class Upstream(AISProvider):
        name = "live"
        calls = 0

        def _fetch(self, bbox: BoundingBox, window: TimeWindow) -> pd.DataFrame:
            self.calls += 1
            return normalize_ais(pd.DataFrame(), self.name)

    upstream = Upstream()
    moment = pd.Timestamp("2026-03-15T12:00Z").to_pydatetime()
    window = TimeWindow.around(moment, timedelta(minutes=30), timedelta(minutes=30))
    provider = ReplayAISProvider(tmp_path, upstream)
    first = provider.fetch(aoi, window)
    second = ReplayAISProvider(tmp_path).fetch(aoi, window)
    assert upstream.calls == 1
    assert first.empty and second.empty
    assert list(first.columns) == list(second.columns)
