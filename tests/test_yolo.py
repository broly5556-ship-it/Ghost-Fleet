"""YOLO wrapper. The last test needs the optional packages in requirements-yolo.txt."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from shapely.geometry import Polygon

from src.geo import geodesic_distance_m, pixel_to_latlon
from src.vision.detector import Chip, YoloDetector, detect_scene
from src.vision.land_mask import LandMask
from tests.conftest import PaintedShip, PaintScene


class Tensor:
    def __init__(self, values: Any) -> None:
        self._values = np.array(values, np.float32)

    def cpu(self) -> Tensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._values


class FakeModel:
    """Stands in for ultralytics.YOLO: boxes the bright pixels of the image it is given."""

    names: dict[int, str] = {0: "ship"}  # noqa: RUF012

    def __init__(self, weights: str, task: str) -> None:
        self.weights = weights

    def predict(self, image: np.ndarray, **options: Any) -> list[Any]:
        assert image.dtype == np.uint8 and image.shape[2] == 3
        assert options["imgsz"] == max(image.shape[:2])  # No resizing: 10 m stays 10 m.
        rows, cols = np.nonzero(image[..., 0] > 215)
        box = [[cols.min(), rows.min(), cols.max() + 1, rows.max() + 1]] if len(rows) else []
        xyxy = np.array(box, np.float32).reshape(-1, 4)
        return [
            SimpleNamespace(boxes=SimpleNamespace(xyxy=Tensor(xyxy), conf=Tensor([0.8] * len(box))))
        ]


@pytest.fixture
def weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    module = ModuleType("ultralytics")
    module.YOLO = FakeModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", module)
    path = tmp_path / "best.pt"
    path.touch()
    return path


def test_ship_on_a_chip_corner_is_found_once(paint_scene: PaintScene, weights: Path) -> None:
    scene = paint_scene([PaintedShip(640, 512, length_m=200, angle_deg=30)])

    result = detect_scene(scene, YoloDetector(weights), LandMask(Polygon(), scene.crs))

    [ship] = result.ships
    assert geodesic_distance_m((ship.lat, ship.lon), pixel_to_latlon(scene, 640, 512)) < 15
    assert ship.length_m == pytest.approx(200, abs=30)
    assert ship.confidence == pytest.approx(0.8)


def test_weights_must_exist_and_know_only_ships(
    weights: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(FileNotFoundError, match="train_yolo_sar"):
        YoloDetector(weights.with_name("missing.pt"))
    monkeypatch.setattr(FakeModel, "names", {0: "person", 8: "boat"})
    with pytest.raises(ValueError, match="SAR ships only"):
        YoloDetector(weights)


def test_missing_package_says_how_to_install_it(
    weights: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "ultralytics", None)

    with pytest.raises(ImportError, match=r"requirements-yolo\.txt"):
        YoloDetector(weights)


def test_real_ultralytics_model_runs(tmp_path: Path) -> None:
    """An untrained network finds nothing useful, but it proves the real API still fits."""
    ultralytics = pytest.importorskip("ultralytics")
    model = ultralytics.YOLO("yolo26n.yaml", task="detect", verbose=False)
    model.model.names = {0: "ship"}
    model.save(tmp_path / "untrained.pt")
    rng = np.random.default_rng(0)
    vv, vh = rng.gamma(4.4, 0.01, (2, 320, 320)).astype(np.float32)

    detector = YoloDetector(tmp_path / "untrained.pt", min_confidence=0.0001, device="cpu")
    boxes = detector.detect(Chip(vv, vh, np.zeros((320, 320), np.bool_), 10.0))

    assert all(0 <= b.row_min < b.row_max <= 320 and 0 < b.confidence <= 1 for b in boxes)
