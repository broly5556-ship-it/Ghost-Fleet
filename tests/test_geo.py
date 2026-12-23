import numpy as np
import pytest
import rasterio

from src.contracts import BoundingBox
from src.geo import (
    destination,
    geodesic_distance_m,
    latlon_to_pixel,
    pad_bbox,
    pixel_to_latlon,
    project,
    sar_azimuth_shift_m,
    unproject,
    utm_crs,
)
from src.ingestion.mock_provider import SyntheticDataset


@pytest.mark.parametrize(
    ("lat", "lon", "expected"),
    [
        (-1.8, -92.2, "EPSG:32715"),
        (51.5, -0.1, "EPSG:32630"),
        (-45.0, -60.5, "EPSG:32720"),
        (0.0, 180.0, "EPSG:32660"),
        (60.0, 5.0, "EPSG:32632"),  # Norway exception
        (78.0, 15.0, "EPSG:32633"),  # Svalbard exception
    ],
)
def test_utm_zone(lat: float, lon: float, expected: str) -> None:
    assert utm_crs(lat, lon) == expected


def test_projection_against_a_known_point() -> None:
    # On a zone's central meridian the easting is exactly 500 km, and on the equator the
    # northing is 0 (north) or 10,000 km (south).
    assert project(0, -93, "EPSG:32615") == pytest.approx((500_000, 0), abs=0.01)
    assert project(0, -93, "EPSG:32715") == pytest.approx((500_000, 10_000_000), abs=0.01)
    assert unproject(500_000, 10_000_000, "EPSG:32715") == pytest.approx((0, -93), abs=1e-7)


def test_pixel_to_latlon_round_trip_and_agreement_with_rasterio(dataset: SyntheticDataset) -> None:
    scene = dataset.scene
    for row, col in [(0, 0), (0.5, 0.5), (1023.25, 77.75), (2048, 2048)]:
        lat, lon = pixel_to_latlon(scene, row, col)
        assert latlon_to_pixel(scene, lat, lon) == pytest.approx((row, col), abs=1e-3)

    with rasterio.open(scene.raster_path) as raster:
        x, y = raster.xy(100, 200)  # rasterio gives the centre of the pixel
        assert unproject(x, y, scene.crs) == pytest.approx(pixel_to_latlon(scene, 100.5, 200.5))


def test_one_pixel_is_ten_metres_on_the_ground(dataset: SyntheticDataset) -> None:
    a = pixel_to_latlon(dataset.scene, 500, 500)
    b = pixel_to_latlon(dataset.scene, 500, 600)
    # UTM scale distorts by at most 0.1 %.
    assert geodesic_distance_m(a, b) == pytest.approx(1000, rel=1e-3)


@pytest.mark.parametrize("center_lat", [-1.8, 0.0, 47.0, -60.0])
def test_padding_reaches_the_margin_on_every_side(center_lat: float) -> None:
    box = BoundingBox(west=-60, south=center_lat - 0.5, east=-59, north=center_lat + 0.5)
    padded = pad_bbox(box, 10_000)
    for lat in np.linspace(box.south, box.north, 5):
        assert geodesic_distance_m((lat, box.west), (lat, padded.west)) >= 9_999
        assert geodesic_distance_m((lat, box.east), (lat, padded.east)) >= 9_999
    assert geodesic_distance_m((box.south, -60), (padded.south, -60)) == pytest.approx(10_000)
    assert geodesic_distance_m((box.north, -60), (padded.north, -60)) == pytest.approx(10_000)


def test_azimuth_shift() -> None:
    # Satellite flying due north and looking east, 30 degree incidence, 10 m/s ship:
    # 850 km / 7.5 km/s * 10 m/s * sin(30) = 566.7 m.
    ten_mps = 10 / 0.514444
    assert sar_azimuth_shift_m(ten_mps, 270, 0, 30) == pytest.approx(566.7, abs=0.1)
    assert sar_azimuth_shift_m(ten_mps, 90, 0, 30) == pytest.approx(-566.7, abs=0.1)
    assert sar_azimuth_shift_m(ten_mps, 0, 0, 30) == pytest.approx(0, abs=1e-6)


def test_destination_goes_backwards() -> None:
    start = (-1.8, -92.2)
    assert destination(*destination(*start, 40, 5000), 40, -5000) == pytest.approx(start, abs=1e-6)
