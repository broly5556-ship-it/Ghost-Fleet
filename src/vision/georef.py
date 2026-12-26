"""From pixels to places and sizes."""

from __future__ import annotations

import math

import numpy as np

from src.contracts import DetectorKind, PixelBox, SARDetection, SARScene
from src.geo import pixel_to_latlon
from src.vision.preprocess import FloatImage, Mask
from src.vision.tiling import RawDetection

SENTINEL1_RESOLUTION_M = 21.0
"""Width of a point target at half power in an IW GRDH image (about 20 m by 22 m)."""


def to_sar_detection(
    scene: SARScene, raw: RawDetection, detection_id: str, detector: DetectorKind
) -> SARDetection:
    """Georeference a box given in scene pixels. Its position is the centre of the box."""
    pixel_box = PixelBox(
        row_min=max(raw.row_min, 0),
        col_min=max(raw.col_min, 0),
        row_max=min(raw.row_max, scene.height),
        col_max=min(raw.col_max, scene.width),
    )
    lat, lon = pixel_to_latlon(scene, *pixel_box.center)
    b = pixel_box
    return SARDetection(
        detection_id=detection_id,
        scene_id=scene.scene_id,
        detector=detector,
        confidence=raw.confidence,
        pixel_box=pixel_box,
        lat=lat,
        lon=lon,
        corners=(
            pixel_to_latlon(scene, b.row_min, b.col_min),
            pixel_to_latlon(scene, b.row_min, b.col_max),
            pixel_to_latlon(scene, b.row_max, b.col_max),
            pixel_to_latlon(scene, b.row_max, b.col_min),
        ),
        length_m=raw.length_m,
        width_m=raw.width_m,
    )


def measure_hull(contrast: FloatImage, blob: Mask, pixel_m: float) -> tuple[float, float]:
    """Estimate a ship's length and width in metres from the pixels it lights up.

    ``contrast`` is brightness relative to the surrounding sea (sea is about 1) and ``blob`` marks
    the ship. The ship's own axis is found first, so a ship lying diagonally is not measured by
    its box. Radar blur makes every ship look bigger, by an amount that grows with its
    brightness, and that is subtracted. Most hulls are narrower than the 20 m resolution, so
    treat the width as a rough upper guide.
    """
    rows, cols = np.nonzero(blob)
    values = contrast[rows, cols].astype(np.float64)
    points = np.stack([rows, cols], axis=1) * pixel_m
    centered = points - np.average(points, axis=0, weights=values)
    axes = np.linalg.eigh(np.cov(centered.T, aweights=values, ddof=0))[1]
    spans = np.ptp(centered @ axes, axis=0) + pixel_m

    sigma = SENTINEL1_RESOLUTION_M / 2.355
    peak, edge = float(np.percentile(values, 90)), float(np.min(values))
    blur = 2 * sigma * math.sqrt(2 * math.log(max(peak / max(edge, 1e-6), 1.0)))
    length, width = sorted((max(float(span) - blur, pixel_m / 2) for span in spans), reverse=True)
    return length, width
