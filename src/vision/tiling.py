"""Cutting a scene into overlapping chips, and merging what is found in them."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Tile:
    """A window of the scene, in scene pixels."""

    row: int
    col: int
    height: int
    width: int


@dataclass(frozen=True)
class RawDetection:
    """A box in pixels, relative to a chip or to the whole scene."""

    row_min: float
    col_min: float
    row_max: float
    col_max: float
    confidence: float
    length_m: float
    width_m: float
    cut: bool = False
    """The box touches a chip edge that is not a scene edge, so part of the ship may be missing."""

    def placed_in(self, tile: Tile, scene_height: int, scene_width: int) -> RawDetection:
        """Move a box from chip to scene pixels, noting whether the chip edge cut it."""
        margin = 1.0
        cut = (
            (tile.row > 0 and self.row_min <= margin)
            or (tile.col > 0 and self.col_min <= margin)
            or (tile.row + tile.height < scene_height and self.row_max >= tile.height - margin)
            or (tile.col + tile.width < scene_width and self.col_max >= tile.width - margin)
        )
        return replace(
            self,
            row_min=self.row_min + tile.row,
            col_min=self.col_min + tile.col,
            row_max=self.row_max + tile.row,
            col_max=self.col_max + tile.col,
            cut=cut,
        )


def make_tiles(height: int, width: int, size: int = 640, overlap: float = 0.2) -> list[Tile]:
    """Cover a scene with ``size`` pixel chips that overlap by at least ``overlap``.

    The last row and column are shifted inwards so that every chip is full size. Every ship
    shorter than the overlap (1.28 km by default at 10 m) is whole in at least one chip.
    """
    if size < 1 or not 0 <= overlap < 1:
        raise ValueError("size must be positive and overlap in [0, 1)")
    step = max(1, int(size * (1 - overlap)))

    def starts(length: int) -> list[int]:
        if length <= size:
            return [0]
        return [*range(0, length - size, step), length - size]

    return [
        Tile(row, col, min(size, height), min(size, width))
        for row in starts(height)
        for col in starts(width)
    ]


def merge_detections(
    detections: Sequence[RawDetection], max_iou: float = 0.3, max_covered: float = 0.6
) -> list[RawDetection]:
    """Global non-maximum suppression: keep one box per ship across all chips.

    Plain IoU is not enough at chip edges, because half a ship overlaps the whole ship too
    little to be recognised as a duplicate. So boxes that were cut by a chip edge rank last, and
    a box is also dropped when ``max_covered`` of the smaller of the two is shared.
    """
    if not detections:
        return []
    boxes = np.array([(d.row_min, d.col_min, d.row_max, d.col_max) for d in detections])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    # Position breaks ties, so the result does not depend on the order chips were processed in.
    order = sorted(
        range(len(detections)),
        key=lambda i: (detections[i].cut, -detections[i].confidence, *boxes[i]),
    )
    alive = np.ones(len(detections), np.bool_)
    kept = []
    for index in order:
        if not alive[index]:
            continue
        kept.append(detections[index])
        top_left = np.maximum(boxes[index, :2], boxes[:, :2])
        bottom_right = np.minimum(boxes[index, 2:], boxes[:, 2:])
        shared = np.prod(np.maximum(bottom_right - top_left, 0), axis=1)
        iou = shared / (areas[index] + areas - shared)
        covered = shared / np.minimum(areas[index], areas)
        alive &= (iou <= max_iou) & (covered <= max_covered)
    return kept
