from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import Point, box

from src.contracts import BoundingBox, DetectorKind, PixelBox, SARDetection
from src.geo import destination, geodesic_distance_m
from src.matching.structures import recurring_targets, structures_from_files
from src.matching.zones import ZoneKind, Zones


def test_zones_are_found_by_name_in_any_projection(tmp_path: Path) -> None:
    reserve, sea = tmp_path / "reserve.geojson", tmp_path / "sea.gpkg"
    gpd.GeoDataFrame(
        {"NAME": ["Marine Reserve", "Elsewhere"]},
        geometry=[box(-92, -2, -91, -1), box(10, 50, 11, 51)],
        crs="EPSG:4326",
    ).to_file(reserve)
    gpd.GeoDataFrame({"id": [1]}, geometry=[box(-93, -3, -90, 0)], crs="EPSG:4326").to_crs(
        "EPSG:3857"
    ).to_file(sea)
    files = {ZoneKind.MPA: [reserve], ZoneKind.EEZ: [sea]}

    zones = Zones.from_files(files, near=BoundingBox(west=-93, south=-3, east=-90, north=0))

    assert [(z.kind, z.name) for z in zones.at(-1.5, -91.5)] == [
        (ZoneKind.MPA, "Marine Reserve"),
        (ZoneKind.EEZ, "sea"),
    ]
    assert [z.name for z in zones.at(-2.5, -92.5)] == ["sea"]
    assert zones.at(50.5, 10.5) == []  # outside `near`, so not even loaded
    assert Zones().at(0, 0) == []


def test_structures_from_points_and_outlines(tmp_path: Path) -> None:
    path = tmp_path / "platforms.geojson"
    gpd.GeoDataFrame(
        geometry=[Point(-118.1, 33.6), box(-118.2, 33.6, -118.1, 33.8)], crs="EPSG:4326"
    ).to_file(path)

    first, second = structures_from_files([path])

    assert first == pytest.approx((33.6, -118.1))
    assert second == pytest.approx((33.7, -118.15))


def _seen(at: tuple[float, float]) -> SARDetection:
    return SARDetection(
        detection_id="d", scene_id="s", detector=DetectorKind.CFAR, confidence=1,
        pixel_box=PixelBox(row_min=0, col_min=0, row_max=1, col_max=1),
        lat=at[0], lon=at[1], corners=(at, at, at, at), length_m=80, width_m=40,
    )  # fmt: skip


def test_only_targets_in_the_same_spot_every_time_are_fixed() -> None:
    platform, anchorage = (33.6, -118.1), (33.7, -118.2)
    images = [
        [
            _seen(destination(*platform, number * 120, 20)),
            _seen(destination(*anchorage, 90, number * 150)),
        ]
        for number in range(3)
    ]

    [place] = recurring_targets(images)

    assert geodesic_distance_m(place, platform) < 25
    assert recurring_targets(images[:2]) == []
    assert recurring_targets([images[0] * 3]) == []  # three times in one image proves nothing
    assert recurring_targets([[], [], []]) == []
    with pytest.raises(ValueError, match="two images"):
        recurring_targets(images, min_images=1)
