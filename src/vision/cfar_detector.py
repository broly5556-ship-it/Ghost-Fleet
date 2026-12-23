"""CFAR: the classical radar ship detector. It needs no training and no GPU."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.ndimage import binary_dilation, find_objects, label, uniform_filter
from scipy.stats import gamma

from src.contracts import DetectorKind
from src.vision.detector import Chip, Detector
from src.vision.georef import measure_hull
from src.vision.preprocess import FloatImage, Mask
from src.vision.tiling import RawDetection

_EIGHT_NEIGHBOURS = np.ones((3, 3), np.bool_)
_NEVER_SEA = 20.0
"""Brightness over the chip's median (13 dB) that neither speckle nor rough patches reach."""
_MAX_SHIP_AREA_M2 = 100_000.0
"""More than the largest ship covers on radar, blur included."""


class CfarDetector(Detector):
    """Constant False Alarm Rate detection.

    Each pixel is compared with the sea in a square ring around it, and reported when speckle
    alone would make it that bright less than once in ``1 / false_alarm_rate`` pixels. The
    threshold follows the local sea, so it rises in rough water and falls in calm water.

    Two radar artefacts would pass that test and look like ghost vessels, so they are removed:

    * the bright cross a strong target draws around itself (side lobes), by dropping targets
      close to one that is ``side_lobe_db`` brighter;
    * smeared copies of a ship several kilometres away (azimuth ambiguities) and breaking waves,
      which are faint in the VH band, by requiring ``min_vh_contrast_db`` there.

    The confidence it reports, ``1 - threshold / brightness``, says how far a target rises above
    its threshold: 0 at the threshold, 0.5 at twice it, 0.9 at ten times. It is not a
    probability, and it is not comparable with YOLO's confidence.
    """

    kind = DetectorKind.CFAR

    def __init__(
        self,
        false_alarm_rate: float = 1e-7,
        guard_m: float = 250.0,
        background_m: float = 450.0,
        min_vh_contrast_db: float = 8.0,
        side_lobe_db: float = 17.0,
        side_lobe_reach_m: float = 500.0,
        min_pixels: int = 3,
    ) -> None:
        if not 0 < false_alarm_rate < 1:
            raise ValueError("false_alarm_rate must be between 0 and 1")
        if not 0 < guard_m < background_m:
            raise ValueError("guard_m must be positive and smaller than background_m")
        self._guard_m = guard_m
        self._background_m = background_m
        self._min_vh_contrast = 10 ** (min_vh_contrast_db / 10)
        self._side_lobe_ratio = 10 ** (side_lobe_db / 10)
        self._side_lobe_reach_m = side_lobe_reach_m
        self._min_pixels = min_pixels
        # Threshold as a multiple of the sea level, tabulated by the number of looks.
        self._looks = np.geomspace(0.3, 30, 200)
        self._factors = gamma.isf(false_alarm_rate, self._looks) / self._looks

    def detect(self, chip: Chip) -> list[RawDetection]:
        sea = chip.sea
        if not sea.any():
            return []
        # Ships must be left out of the sea estimate, or ships anchored close together would hide
        # each other. Start with obvious ships, then add what a first pass finds.
        targets = self._obvious_ships(chip, sea)
        contrast, _, threshold = self._contrast(chip, sea & ~targets)
        targets |= _grown(sea & (contrast > threshold))
        contrast, vh_contrast, threshold = self._contrast(chip, sea & ~targets)

        found: list[RawDetection] = []
        peaks: list[float] = []
        for blob, (row, col) in self._blobs(contrast, sea, threshold):
            area = np.s_[row : row + blob.shape[0], col : col + blob.shape[1]]
            strength = float(np.max((contrast[area] / threshold[area])[blob]))
            if (
                strength <= 1
                or blob.sum() < self._min_pixels
                or np.max(vh_contrast[area][blob]) < self._min_vh_contrast
            ):
                continue
            length, width = measure_hull(contrast[area], blob, chip.pixel_m)
            peaks.append(float(np.max(contrast[area][blob])))
            found.append(
                RawDetection(
                    float(row), float(col),
                    float(row + blob.shape[0]), float(col + blob.shape[1]),
                    1 - 1 / strength, length, width,
                )
            )  # fmt: skip
        return self._without_side_lobes(found, peaks, chip.pixel_m)

    def _obvious_ships(self, chip: Chip, sea: Mask) -> Mask:
        """Mark compact spots brighter than any sea.

        Larger bright areas are land that the coastline file missed. They must keep raising the
        threshold around them, or every building there would be reported.
        """
        vv, vh = (band / max(float(np.median(band[sea])), 1e-12) for band in (chip.vv, chip.vh))
        labels, count = label(_grown(sea & (vv + vh > 2 * _NEVER_SEA)), _EIGHT_NEIGHBOURS)
        areas = np.bincount(labels.ravel(), minlength=count + 1) * chip.pixel_m**2
        compact = areas < _MAX_SHIP_AREA_M2
        compact[0] = False
        return np.asarray(compact[labels], np.bool_)

    def _blobs(
        self, contrast: FloatImage, sea: Mask, threshold: FloatImage
    ) -> Iterator[tuple[Mask, tuple[int, int]]]:
        """Yield the outline of each candidate and its top-left corner."""
        # A ship's dimmer parts fall below the threshold, so start from a lower one.
        outline = sea & (contrast > np.maximum(2.5, threshold / 3))
        labels, _ = label(outline, _EIGHT_NEIGHBOURS)
        wanted = set(np.unique(labels[outline & (contrast > threshold)]).tolist())
        for number, area in enumerate(find_objects(labels), start=1):
            if number not in wanted:
                continue
            values = np.where(labels[area] == number, contrast[area], 0)
            # Cut the outline 15 dB below its peak, or side lobes would stretch bright ships.
            # That can also separate two ships whose glow had merged.
            core = values > 0.03 * values.max()
            parts, _ = label(binary_dilation(core, _EIGHT_NEIGHBOURS), _EIGHT_NEIGHBOURS)
            for part in range(1, int(parts.max()) + 1):
                blob = core & (parts == part)
                rows, cols = (np.flatnonzero(blob.any(axis=axis)) for axis in (1, 0))
                inner = np.s_[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
                yield blob[inner], (area[0].start + int(rows[0]), area[1].start + int(cols[0]))

    def _without_side_lobes(
        self, found: list[RawDetection], peaks: list[float], pixel_m: float
    ) -> list[RawDetection]:
        if len(found) < 2:
            return found
        centers = np.array([(d.row_min + d.row_max, d.col_min + d.col_max) for d in found]) / 2
        brightness = np.array(peaks)
        kept = []
        for index, detection in enumerate(found):
            distance = np.hypot(*(centers - centers[index]).T) * pixel_m
            brighter = brightness > brightness[index] * self._side_lobe_ratio
            if not (brighter & (distance < self._side_lobe_reach_m)).any():
                kept.append(detection)
        return kept

    def _contrast(self, chip: Chip, background: Mask) -> tuple[FloatImage, FloatImage, FloatImage]:
        """Brightness over the local sea level (VV+VH average, and VH alone) and the threshold."""
        guard = 2 * round(self._guard_m / chip.pixel_m) + 1
        outer = 2 * round(self._background_m / chip.pixel_m) + 1
        weight = background.astype(np.float64)
        share = _ring_sum(weight, guard, outer)
        # Too little sea to judge by, for example in a narrow harbour.
        enough = share > 0.1 * (outer**2 - guard**2)
        share = np.maximum(share, 1)

        def over_sea(band: FloatImage) -> npt.NDArray[np.float64]:
            values = np.where(np.isfinite(band), band, 0).astype(np.float64)
            level = _ring_sum(values * weight, guard, outer) / share
            return np.asarray(values / np.maximum(level, 1e-12))

        vh_contrast = over_sea(chip.vh)
        contrast = (over_sea(chip.vv) + vh_contrast) / 2

        mean = np.maximum(_ring_sum(contrast * weight, guard, outer) / share, 1e-6)
        spread = _ring_sum(contrast**2 * weight, guard, outer) / share - mean**2
        looks = mean**2 / np.maximum(spread, 1e-9)
        threshold = np.where(enough, mean * np.interp(looks, self._looks, self._factors), np.inf)
        return (
            contrast.astype(np.float32),
            vh_contrast.astype(np.float32),
            threshold.astype(np.float32),
        )


def _grown(targets: Mask) -> Mask:
    """Add the blurred rim of each target."""
    return np.asarray(binary_dilation(targets, _EIGHT_NEIGHBOURS, iterations=3))


def _ring_sum(values: npt.NDArray[Any], inner: int, outer: int) -> npt.NDArray[np.float64]:
    """Sum over a square window minus its centre. Nothing outside the chip is counted."""
    whole = uniform_filter(values, outer, mode="constant") * outer**2
    hole = uniform_filter(values, inner, mode="constant") * inner**2
    return np.asarray(np.maximum(whole - hole, 0))
