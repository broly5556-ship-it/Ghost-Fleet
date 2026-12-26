from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from rasterio.transform import from_origin
from shapely.geometry import Polygon, box

from src.ingestion.errors import DataUnavailableError
from src.vision.land_mask import LandMask, natural_earth_files
from tests.conftest import FakeApi, PaintScene

CRS = "EPSG:32631"
# Land west of x = 501000 in a scene whose left edge is x = 500000.
LAND = box(490_000, 5_880_000, 501_000, 5_910_000)


def outline(x: float, y: float = 5_895_000, half: float = 30) -> Polygon:
    return box(x - half, y - half, x + half, y + half)


def test_pixels_on_land() -> None:
    land = LandMask(LAND, CRS).pixels(from_origin(500_000, 5_900_000, 10, 10), (50, 200))

    assert land[:, :100].all() and not land[:, 100:].any()


@pytest.mark.parametrize(
    ("offshore_m", "excluded"), [(-500, True), (10, True), (149, True), (151, False), (900, False)]
)
def test_buffer_is_in_metres(offshore_m: float, excluded: bool) -> None:
    mask = LandMask(LAND, CRS, buffer_m=150)
    x = 501_000 + offshore_m

    assert mask.excludes(x, 5_895_000, outline(x)) is excluded
    assert mask.distance_m(x, 5_895_000) == pytest.approx(max(offshore_m, 0))


def test_a_long_target_that_reaches_the_quay_is_excluded() -> None:
    mask = LandMask(LAND, CRS, buffer_m=150)

    assert mask.excludes(501_180, 5_895_000, outline(501_180, half=190))


def test_open_ocean_has_no_distance_and_excludes_nothing() -> None:
    mask = LandMask(Polygon(), CRS)

    assert mask.distance_m(501_000, 5_895_000) is None
    assert not mask.excludes(501_000, 5_895_000, outline(501_000))
    assert not mask.pixels(from_origin(500_000, 5_900_000, 10, 10), (5, 5)).any()


def test_loads_nearby_land_in_any_crs(paint_scene: PaintScene, tmp_path: Path) -> None:
    scene = paint_scene([], size=64)
    far = box(100_000, 1_000_000, 110_000, 1_010_000)
    file = tmp_path / "land.gpkg"
    gpd.GeoSeries([LAND, far], crs=CRS).to_file(file)

    mask = LandMask.for_scene(scene, [file])

    assert mask.crs == scene.crs
    assert mask.distance_m(501_400, 5_895_000) == pytest.approx(400, abs=1)
    with pytest.raises(ValueError, match="coastline"):
        LandMask.for_scene(scene, [])


def test_natural_earth_is_downloaded_once(fake_api: type[FakeApi], tmp_path: Path) -> None:
    api = fake_api(lambda *_: (200, b'{"type": "FeatureCollection", "features": []}'))

    files = natural_earth_files(tmp_path, api.http)
    natural_earth_files(tmp_path, api.http)

    assert len(files) == len(api.calls) == 2
    files[0].write_bytes(b"")
    with pytest.raises(DataUnavailableError):
        natural_earth_files(tmp_path, api.http)
    assert np.all([file.parent == tmp_path for file in files])
