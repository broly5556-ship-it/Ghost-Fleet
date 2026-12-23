import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from rasterio.io import MemoryFile

from src.contracts import BoundingBox, OrbitDirection, TimeWindow
from src.geo import latlon_to_pixel
from src.ingestion.errors import ProviderRequestError, ProviderResponseError
from src.ingestion.mock_provider import ReplaySARProvider
from src.ingestion.sar_client import (
    RasterGrid,
    SentinelHubProvider,
    load_scene,
    parse_product,
)
from tests.conftest import FakeApi

PRODUCT = "S1A_IW_GRDH_1SDV_20260315T115204_20260315T115229_036113_043BC9_2981"
START = datetime(2026, 3, 15, 11, 52, 4, tzinfo=UTC)
WINDOW = TimeWindow(start=START - timedelta(days=1), end=START + timedelta(days=1))


def _feature(product_id: str = PRODUCT, orbit: str = "descending") -> dict[str, Any]:
    return {
        "id": product_id,
        "properties": {"datetime": "2026-03-15T11:52:04Z", "sat:orbit_state": orbit},
    }


def _tiff(body: dict[str, Any], valid: Any = None) -> bytes:
    """A Process API answer whose VV value encodes each pixel's own easting and northing."""
    width, height = body["output"]["width"], body["output"]["height"]
    min_x, _, _, max_y = body["input"]["bounds"]["bbox"]
    xs = min_x + 10 * (np.arange(width) + 0.5)
    ys = max_y - 10 * (np.arange(height) + 0.5)
    data = np.ones((3, height, width), np.float32)
    data[0] = xs[None, :] % 100_000
    data[1] = ys[:, None] % 100_000
    if valid is not None:
        data[2] = valid(xs)[None, :]
    with MemoryFile() as memory:
        with memory.open(driver="GTiff", width=width, height=height, count=3,
                         dtype="float32") as target:  # fmt: skip
            target.write(data)
        return bytes(memory.read())


class SentinelHubStub:
    def __init__(self, features: list[dict[str, Any]] | None = None, valid: Any = None) -> None:
        self.features = [_feature()] if features is None else features
        self.valid = valid
        self.tokens = 0

    def __call__(self, method: str, url: str, kwargs: dict[str, Any]) -> Any:
        if "openid-connect" in url:
            self.tokens += 1
            return 200, {"access_token": f"t{self.tokens}", "expires_in": 600}
        assert kwargs["headers"]["Authorization"] == f"Bearer t{self.tokens}"
        if url.endswith("/catalog/v1/search"):
            return 200, {"features": self.features, "context": {"returned": 1}}
        assert url == "https://sh.dataspace.copernicus.eu/process/v1"
        return 200, _tiff(kwargs["json"], self.valid)


def _provider(api: FakeApi, tmp_path: Path, **kwargs: Any) -> SentinelHubProvider:
    return SentinelHubProvider("id", "secret", tmp_path, http=api.http, **kwargs)


def test_product_times_come_from_the_id() -> None:
    product = parse_product(_feature())
    assert (product.start, product.end) == (START, START + timedelta(seconds=25))
    assert product.platform == "S1A"
    assert product.orbit is OrbitDirection.DESCENDING


@pytest.mark.parametrize(
    "feature",
    [_feature("S1A_EW_GRDM_1SDH_20260315T115204_20260315T115229_1_2_3"), _feature(orbit="")],
)
def test_unsuitable_products_are_rejected(feature: dict[str, Any]) -> None:
    with pytest.raises(ProviderResponseError):
        parse_product(feature)


def test_grid_covers_the_area_with_whole_pixels(aoi: BoundingBox) -> None:
    grid = RasterGrid.covering(aoi, 10)
    assert grid.crs == "EPSG:32715"
    assert grid.min_x % 10 == grid.max_y % 10 == 0
    windows = list(grid.windows(1000))
    assert sum(w.width * w.height for w in windows) == grid.width * grid.height
    assert max(max(w.width, w.height) for w in windows) <= 1000


def test_download_records_the_scene_metadata(aoi: BoundingBox, tmp_path: Path) -> None:
    api = FakeApi(SentinelHubStub())
    [scene] = _provider(api, tmp_path).fetch_scenes(aoi, WINDOW)

    assert scene.scene_id == PRODUCT
    assert scene.t_sar == START + timedelta(seconds=12.5)
    assert scene.orbit_direction is OrbitDirection.DESCENDING
    assert scene.pixel_size_x_m == scene.pixel_size_y_m == 10
    assert scene.bounds_wgs84.contains(aoi)
    assert scene.valid_data_fraction == 1
    with rasterio.open(scene.raster_path) as raster:
        assert raster.crs.to_string() == scene.crs == "EPSG:32715"
        assert tuple(raster.transform)[:6] == scene.transform
        assert (raster.width, raster.height) == (scene.width, scene.height)
        assert raster.descriptions == ("VV", "VH")
    row, col = latlon_to_pixel(scene, *aoi.centroid)
    assert (row, col) == pytest.approx((scene.height / 2, scene.width / 2), abs=2)
    assert load_scene(next(tmp_path.glob("*.scene.json"))) == scene
    assert not list(tmp_path.glob("*.part"))


def test_process_request_asks_for_unfiltered_dual_pol_from_one_pass(
    aoi: BoundingBox, tmp_path: Path
) -> None:
    api = FakeApi(SentinelHubStub())
    _provider(api, tmp_path).fetch_scenes(aoi, WINDOW, OrbitDirection.DESCENDING)
    search, process = api.calls[1][2]["json"], api.calls[2][2]["json"]
    assert search["filter"].endswith("sat:orbit_state='descending'")
    source = process["input"]["data"][0]
    assert source["dataFilter"]["timeRange"] == {
        "from": "2026-03-15T11:52:03Z",
        "to": "2026-03-15T11:52:29Z",
    }
    assert source["dataFilter"]["acquisitionMode"] == "IW"
    assert source["dataFilter"]["polarization"] == "DV"
    assert source["processing"]["speckleFilter"] == {"type": "NONE"}
    assert process["input"]["bounds"]["properties"]["crs"].endswith("/EPSG/0/32715")


def test_large_areas_are_stitched_without_seams(aoi: BoundingBox, tmp_path: Path) -> None:
    api = FakeApi(SentinelHubStub())
    provider = _provider(api, tmp_path)
    provider.MAX_REQUEST_PIXELS = 900
    [scene] = provider.fetch_scenes(aoi, WINDOW)
    assert sum(url.endswith("/process/v1") for _, url, _ in api.calls) == 9
    with rasterio.open(scene.raster_path) as raster:
        data = raster.read()
    a, _, c, _, e, f = scene.transform
    xs = (c + a * (np.arange(scene.width) + 0.5)) % 100_000
    ys = (f + e * (np.arange(scene.height) + 0.5)) % 100_000
    np.testing.assert_allclose(data[0], np.broadcast_to(xs, data[0].shape))
    np.testing.assert_allclose(data[1], np.broadcast_to(ys[:, None], data[1].shape))


def test_pixels_outside_the_swath_are_nan_and_counted(aoi: BoundingBox, tmp_path: Path) -> None:
    middle = sum(RasterGrid.covering(aoi, 10).bounds()[::2]) / 2
    api = FakeApi(SentinelHubStub(valid=lambda xs: xs > middle))
    [scene] = _provider(api, tmp_path).fetch_scenes(aoi, WINDOW)
    assert scene.valid_data_fraction == pytest.approx(0.5, abs=0.01)
    with rasterio.open(scene.raster_path) as raster:
        data = raster.read(1)
        assert math.isnan(raster.nodata)
    assert np.isnan(data[:, 0]).all() and not np.isnan(data[:, -1]).any()


def test_product_without_pixels_in_the_area_is_skipped(aoi: BoundingBox, tmp_path: Path) -> None:
    api = FakeApi(SentinelHubStub(valid=lambda xs: xs < 0))
    assert _provider(api, tmp_path).fetch_scenes(aoi, WINDOW) == []
    assert list(tmp_path.iterdir()) == []


def test_downloaded_scenes_are_reused_and_replayable(aoi: BoundingBox, tmp_path: Path) -> None:
    api = FakeApi(SentinelHubStub())
    provider = _provider(api, tmp_path)
    first = provider.fetch_scenes(aoi, WINDOW)
    calls = len(api.calls)
    assert provider.fetch_scenes(aoi, WINDOW) == first
    assert len(api.calls) == calls + 1  # only the free catalogue search
    assert ReplaySARProvider(tmp_path).fetch_scenes(aoi, WINDOW) == first


def test_failed_download_leaves_nothing_behind(aoi: BoundingBox, tmp_path: Path) -> None:
    stub = SentinelHubStub()

    def handler(method: str, url: str, kwargs: dict[str, Any]) -> Any:
        return (400, {}) if url.endswith("/process/v1") else stub(method, url, kwargs)

    with pytest.raises(ProviderRequestError):
        _provider(FakeApi(handler), tmp_path).fetch_scenes(aoi, WINDOW)
    assert list(tmp_path.iterdir()) == []


def test_oversized_areas_are_refused_before_spending_quota(
    aoi: BoundingBox, tmp_path: Path
) -> None:
    api = FakeApi(SentinelHubStub())
    huge = BoundingBox(west=-95, south=-3, east=-90, north=2)
    with pytest.raises(ValueError, match="smaller area"):
        _provider(api, tmp_path).fetch_scenes(huge, WINDOW)
    assert not any(url.endswith("/process/v1") for _, url, _ in api.calls)


def test_token_is_shared_then_renewed_when_it_expires(aoi: BoundingBox, tmp_path: Path) -> None:
    stub, now = SentinelHubStub(), [0.0]
    provider = _provider(FakeApi(stub), tmp_path, clock=lambda: now[0])
    provider.search(aoi, WINDOW)
    provider.search(aoi, WINDOW)
    assert stub.tokens == 1
    now[0] = 541
    provider.search(aoi, WINDOW)
    assert stub.tokens == 2


def test_rejected_token_is_renewed_once(aoi: BoundingBox, tmp_path: Path) -> None:
    stub, rejections = SentinelHubStub(), [1]

    def handler(method: str, url: str, kwargs: dict[str, Any]) -> Any:
        if "/catalog/" in url and rejections[0] > 0:
            rejections[0] -= 1
            return 401, {}
        return stub(method, url, kwargs)

    assert len(_provider(FakeApi(handler), tmp_path).search(aoi, WINDOW)) == 1
    assert stub.tokens == 2

    rejections[0] = 99
    with pytest.raises(ProviderRequestError):
        _provider(FakeApi(handler), tmp_path).search(aoi, WINDOW)


def test_search_follows_pages_and_drops_duplicates(aoi: BoundingBox, tmp_path: Path) -> None:
    stub = SentinelHubStub()
    later = PRODUCT.replace("T1152", "T1153")
    pages = {
        None: ([_feature(later), _feature()], 2),
        2: ([_feature(PRODUCT[:-4] + "AAAA")], None),
    }

    def handler(method: str, url: str, kwargs: dict[str, Any]) -> Any:
        if "/catalog/" not in url:
            return stub(method, url, kwargs)
        features, following = pages[kwargs["json"].get("next")]
        return 200, {"features": features, "context": {"next": following} if following else {}}

    found = _provider(FakeApi(handler), tmp_path).search(aoi, WINDOW)
    assert [p.start.minute for p in found] == [52, 53]
