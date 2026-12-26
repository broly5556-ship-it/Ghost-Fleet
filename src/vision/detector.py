"""Ship detection over a whole scene, and the YOLO detector.

Every detector implements ``Detector`` and only ever sees one chip, so YOLO and CFAR share the
same tiling, merging, land masking and georeferencing and can be compared fairly.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.windows import Window
from scipy.ndimage import label
from shapely.geometry import Polygon

from src.contracts import DetectorKind, SARDetection, SARScene
from src.geo import project
from src.logging_setup import log_event
from src.vision.georef import measure_hull, to_sar_detection
from src.vision.land_mask import LandMask
from src.vision.preprocess import FloatImage, Mask, to_network_image
from src.vision.tiling import RawDetection, make_tiles, merge_detections

logger = logging.getLogger(__name__)

SHIP_CLASS_NAMES = frozenset({"ship", "vessel", "boat"})


@dataclass(frozen=True)
class Chip:
    """A window of a scene in linear power, as detectors receive it."""

    vv: FloatImage
    vh: FloatImage
    land: Mask
    """True on land. The coastal buffer is applied later."""
    pixel_m: float

    @property
    def sea(self) -> Mask:
        """Pixels that hold radar data and are not land."""
        return np.isfinite(self.vv) & np.isfinite(self.vh) & ~self.land


class Detector(ABC):
    """Finds ships in one chip."""

    kind: DetectorKind

    @abstractmethod
    def detect(self, chip: Chip) -> list[RawDetection]:
        """Boxes in chip pixels. They may include land targets, which are removed later."""


@dataclass(frozen=True)
class SceneDetections:
    """Result of running a detector on a scene."""

    ships: tuple[SARDetection, ...]
    """Targets in open water, brightest evidence first."""
    coastal: tuple[SARDetection, ...]
    """Targets on land or inside the coastal buffer (``on_land`` is true). Not ships to match."""


def detect_scene(
    scene: SARScene,
    detector: Detector,
    land: LandMask,
    tile_size: int = 640,
    overlap: float = 0.2,
) -> SceneDetections:
    """Find the ships in a scene.

    The scene is read chip by chip, so memory use does not depend on its size. ``land`` is
    required: without it every building near the coast would become a ghost vessel.
    """
    if land.crs != scene.crs:
        raise ValueError(f"land mask is in {land.crs} but the scene is in {scene.crs}")
    transform = Affine(*scene.transform)
    tiles = make_tiles(scene.height, scene.width, tile_size, overlap)
    raw: list[RawDetection] = []
    skipped = 0
    with rasterio.open(scene.raster_path) as raster:
        bands = [scene.bands.index(name) + 1 for name in ("VV", "VH")]
        for tile in tiles:
            vv, vh = raster.read(
                bands, window=Window(tile.col, tile.row, tile.width, tile.height)
            ).astype(np.float32)
            corner = transform @ Affine.translation(tile.col, tile.row)
            chip = Chip(vv, vh, land.pixels(corner, vv.shape), scene.pixel_size_x_m)
            if not chip.sea.any():
                skipped += 1
                continue
            raw.extend(
                found.placed_in(tile, scene.height, scene.width) for found in detector.detect(chip)
            )

    merged = merge_detections(raw)
    merged.sort(key=lambda found: (-found.confidence, found.row_min, found.col_min))
    ships: list[SARDetection] = []
    coastal: list[SARDetection] = []
    for number, found in enumerate(merged, start=1):
        detection = to_sar_detection(
            scene, found, f"{scene.scene_id}_{detector.kind}_{number:05d}", detector.kind
        )
        x, y = project(detection.lat, detection.lon, scene.crs)
        outline = Polygon([project(lat, lon, scene.crs) for lat, lon in detection.corners])
        excluded = land.excludes(x, y, outline)
        detection = detection.model_copy(
            update={"on_land": excluded, "distance_to_shore_m": land.distance_m(x, y)}
        )
        (coastal if excluded else ships).append(detection)
    log_event(
        logger,
        logging.INFO,
        "detection_funnel",
        scene=scene.scene_id,
        detector=detector.kind,
        chips=len(tiles),
        chips_without_sea=skipped,
        raw=len(raw),
        after_merge=len(merged),
        after_land_mask=len(ships),
    )
    return SceneDetections(tuple(ships), tuple(coastal))


class YoloDetector(Detector):
    """Ultralytics YOLO with weights trained on SAR ships.

    Only load weights you trained or trust. A ``.pt`` file can run code when it is opened.
    """

    kind = DetectorKind.YOLO

    def __init__(
        self, weights: Path, min_confidence: float = 0.25, device: str | None = None
    ) -> None:
        if not weights.is_file():
            raise FileNotFoundError(
                f"no YOLO weights at {weights}. Train them with notebooks/train_yolo_sar.ipynb, "
                "or use the CFAR detector, which needs no training."
            )
        try:
            from ultralytics import YOLO  # type: ignore[attr-defined,unused-ignore]
        except ImportError as error:
            raise ImportError(
                "YOLO needs extra packages: python -m pip install -r requirements-yolo.txt"
            ) from error
        self._model: Any = YOLO(str(weights), task="detect")
        self._min_confidence = min_confidence
        self._device = device
        names: dict[int, str] = self._model.names
        self._classes = [i for i, name in names.items() if name.lower() in SHIP_CLASS_NAMES]
        if len(names) != len(self._classes):
            raise ValueError(
                f"{weights} was trained on other objects too ({len(names)} classes). Use weights "
                "trained on SAR ships only: photo-trained models do not work on radar."
            )

    def detect(self, chip: Chip) -> list[RawDetection]:
        [result] = self._model.predict(
            to_network_image(chip.vv, chip.vh),
            conf=self._min_confidence,
            imgsz=max(chip.vv.shape),
            device=self._device,
            verbose=False,
        )
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        found = []
        for (left, top, right, bottom), score in zip(boxes, scores, strict=True):
            if right - left < 1 or bottom - top < 1:
                continue
            length, width = _hull_in_box(chip, top, left, bottom, right)
            found.append(
                RawDetection(
                    float(top), float(left), float(bottom), float(right),
                    float(score), length, width,
                )
            )  # fmt: skip
        return found


def _hull_in_box(
    chip: Chip, top: float, left: float, bottom: float, right: float
) -> tuple[float, float]:
    """Measure the ship in a box, using the ring around it as the sea level."""
    ring, rim = 10, 3
    first_row, first_col = max(int(top) - ring, 0), max(int(left) - ring, 0)
    area = np.s_[
        first_row : int(np.ceil(bottom)) + ring,
        first_col : int(np.ceil(right)) + ring,
    ]
    patch = np.nan_to_num(chip.vv[area] + chip.vh[area])
    rows, cols = np.ogrid[: patch.shape[0], : patch.shape[1]]
    rows, cols = rows + first_row + 0.5, cols + first_col + 0.5
    inside = (rows >= top) & (rows < bottom) & (cols >= left) & (cols < right)
    # A box can be tighter than the ship's blurred outline, which measure_hull needs whole.
    around = (rows > top - rim) & (rows < bottom + rim) & (cols > left - rim) & (cols < right + rim)
    outside = patch[~around & chip.sea[area]]
    sea = float(np.median(outside)) if outside.size else float(np.median(patch))
    contrast = (patch / max(sea, 1e-12)).astype(np.float32)
    level = max(4.0, 0.1 * float(np.percentile(contrast[inside], 95)))
    labels, _ = label(around & (contrast > level), np.ones((3, 3)))
    blob = np.isin(labels, np.unique(labels[inside & (labels > 0)]))
    if not (blob & inside).any():
        blob = inside & (contrast >= contrast[inside].max())
    return measure_hull(contrast, blob, chip.pixel_m)
