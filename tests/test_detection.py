"""End-to-end detection on scenes where the right answer is known."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pytest
from shapely.geometry import Polygon, box

from src.contracts import DetectorKind, SARScene
from src.geo import geodesic_distance_m, pixel_to_latlon
from src.ingestion.mock_provider import SyntheticDataset
from src.vision.cfar_detector import CfarDetector
from src.vision.detector import Chip, Detector, detect_scene
from src.vision.land_mask import LandMask
from src.vision.tiling import RawDetection
from tests.conftest import PaintedShip, PaintScene

# The four chips of a painted scene start at 0 and 512 and end at 640 and 1152.
ON_AN_EDGE = [
    pytest.param(300, 640, id="right edge of the left chips"),
    pytest.param(300, 512, id="left edge of the right chips"),
    pytest.param(640, 300, id="bottom edge of the top chips"),
    pytest.param(640, 640, id="corner of the first chip, inside all four"),
    pytest.param(512, 512, id="corner of the last chip, inside all four"),
    pytest.param(576, 576, id="middle of the overlap"),
]


def open_ocean(scene: SARScene) -> LandMask:
    return LandMask(Polygon(), scene.crs)


@pytest.mark.parametrize("angle", [0, 45, 90])
@pytest.mark.parametrize(("row", "col"), ON_AN_EDGE)
def test_ship_on_a_chip_edge_is_found_exactly_once(
    paint_scene: PaintScene, row: float, col: float, angle: float
) -> None:
    scene = paint_scene([PaintedShip(row, col, length_m=200, angle_deg=angle)])

    result = detect_scene(scene, CfarDetector(), open_ocean(scene))

    [ship] = result.ships
    assert not result.coastal
    assert geodesic_distance_m((ship.lat, ship.lon), pixel_to_latlon(scene, row, col)) < 10
    assert ship.length_m == pytest.approx(200, abs=25)
    # The box is the whole ship, not the part one chip saw.
    drawn = Polygon([(b, a) for a, b in ship.corners])
    assert drawn.contains(Polygon([(ship.lon, ship.lat)] * 3).centroid)
    rows = ship.pixel_box.row_max - ship.pixel_box.row_min
    cols = ship.pixel_box.col_max - ship.pixel_box.col_min
    assert max(rows, cols) >= 200 / 10 * max(np.cos(np.radians(angle)), np.sin(np.radians(angle)))


@dataclass
class PerfectDetector(Detector):
    """Reports the visible part of each ship, like a neural network does at a chip edge."""

    ships: list[tuple[int, int]]
    kind = DetectorKind.YOLO

    def detect(self, chip: Chip) -> list[RawDetection]:
        peaks = np.argwhere(chip.vv > 1)
        if not len(peaks):
            return []
        (top, left), (bottom, right) = peaks.min(axis=0), peaks.max(axis=0) + 1
        # The less of the ship it sees, the surer it is: the worst case for merging.
        confidence = 1 / (1 + (bottom - top) * (right - left))
        return [RawDetection(top, left, bottom, right, confidence, 200, 20)]


@pytest.mark.parametrize(("row", "col"), ON_AN_EDGE)
def test_merging_does_not_depend_on_the_detector(
    paint_scene: PaintScene, row: int, col: int
) -> None:
    scene = paint_scene([PaintedShip(row, col, length_m=200, angle_deg=45)])

    [ship] = detect_scene(scene, PerfectDetector([(row, col)]), open_ocean(scene)).ships

    assert geodesic_distance_m((ship.lat, ship.lon), pixel_to_latlon(scene, row, col)) < 10


def test_ships_anchored_close_together_are_counted_separately(paint_scene: PaintScene) -> None:
    ships = [PaintedShip(300 + 25 * i, 640 + 20 * j) for i in range(3) for j in range(3)]
    scene = paint_scene(ships)

    assert len(detect_scene(scene, CfarDetector(), open_ocean(scene)).ships) == 9


@pytest.mark.parametrize(("length", "width"), [(15, 5), (20, 6), (30, 8)])
def test_small_boats_are_found(paint_scene: PaintScene, length: float, width: float) -> None:
    scene = paint_scene([PaintedShip(400, 700, length, width, angle_deg=30)], peak=1.0)

    [boat] = detect_scene(scene, CfarDetector(), open_ocean(scene)).ships

    assert boat.length_m < 60


def test_empty_sea_and_missing_data_raise_no_alarm(paint_scene: PaintScene) -> None:
    scene = paint_scene([PaintedShip(300, 1000)], nodata_columns=700)

    result = detect_scene(scene, CfarDetector(), open_ocean(scene))

    assert len(result.ships) == 1


def test_coastal_targets_are_removed_and_funnel_is_logged(
    paint_scene: PaintScene, caplog: pytest.LogCaptureFixture
) -> None:
    # The coast runs along column 300 (x = 503000). Targets: on land, on the shore, 100 m out,
    # and 1 km out.
    ships = [PaintedShip(200 * i + 200, col) for i, col in enumerate((150, 299, 310, 400))]
    scene = paint_scene(ships)
    land = LandMask(box(490_000, 5_880_000, 503_000, 5_910_000), scene.crs)

    with caplog.at_level(logging.INFO):
        result = detect_scene(scene, CfarDetector(), land)

    [ship] = result.ships
    assert not ship.on_land and ship.distance_to_shore_m == pytest.approx(1000, abs=10)
    assert result.coastal and all(target.on_land for target in result.coastal)
    [line] = [r.getMessage() for r in caplog.records if "detection_funnel" in r.getMessage()]
    assert "after_land_mask=1" in line and f"after_merge={1 + len(result.coastal)}" in line


def test_land_mask_in_another_crs_is_refused(paint_scene: PaintScene) -> None:
    with pytest.raises(ValueError, match="land mask"):
        detect_scene(paint_scene([], size=64), CfarDetector(), LandMask(Polygon(), "EPSG:32632"))


def test_side_lobes_and_ghost_copies_are_not_ships() -> None:
    rng = np.random.default_rng(3)
    vv, vh = (rng.gamma(4.4, level / 4.4, (400, 400)) for level in (0.02, 0.004))
    vv[195:205, 198:202] += 200
    vh[195:205, 198:202] += 40
    for offset in (20, 28):  # The cross around a very bright ship, in both bands.
        vv[198:202, 200 + offset : 203 + offset] += 0.4
        vh[198:202, 200 + offset : 203 + offset] += 0.08
    vv[60:66, 60:66] += 0.4  # A smeared copy of a ship: only in VV.
    chip = Chip(vv.astype(np.float32), vh.astype(np.float32), np.zeros((400, 400), bool), 10.0)

    [ship] = CfarDetector().detect(chip)

    assert 190 < ship.row_min < 200 < ship.row_max < 210


@pytest.mark.parametrize("settings", [{"false_alarm_rate": 0}, {"guard_m": 500}])
def test_bad_cfar_settings_are_refused(settings: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        CfarDetector(**settings)  # type: ignore[arg-type]


def test_synthetic_scene_every_hull_once_and_no_clutter(dataset: SyntheticDataset) -> None:
    scene = dataset.scene
    result = detect_scene(scene, CfarDetector(), LandMask.for_scene(scene, [dataset.land_path]))

    hulls = [vessel for vessel in dataset.truth.vessels if vessel.in_scene]
    assert len(result.ships) == len(hulls)
    for hull in hulls:
        errors = [
            geodesic_distance_m((s.lat, s.lon), (hull.apparent_lat, hull.apparent_lon))
            for s in result.ships
        ]
        assert min(errors) < 20
        nearest = result.ships[int(np.argmin(errors))]
        assert nearest.length_m == pytest.approx(hull.length_m, abs=20)
    # The dock and the two rocks. The buildings are on land, where CFAR does not look.
    assert len(result.coastal) == 3
