from __future__ import annotations

import numpy as np
import pytest

from src.vision.tiling import RawDetection, Tile, make_tiles, merge_detections


def found(
    top: float, left: float, bottom: float, right: float, confidence: float = 0.9
) -> RawDetection:
    return RawDetection(top, left, bottom, right, confidence, 100, 20)


@pytest.mark.parametrize("shape", [(640, 640), (1152, 1152), (1000, 2311), (300, 700), (641, 640)])
def test_tiles_cover_everything_and_overlap(shape: tuple[int, int]) -> None:
    tiles = make_tiles(*shape)

    covered = np.zeros(shape, int)
    for t in tiles:
        assert t.height == min(640, shape[0]) and t.width == min(640, shape[1])
        assert t.row + t.height <= shape[0] and t.col + t.width <= shape[1]
        covered[t.row : t.row + t.height, t.col : t.col + t.width] += 1
    assert covered.min() == 1
    for starts in ({t.row for t in tiles}, {t.col for t in tiles}):
        assert max(np.diff(sorted(starts)), default=0) <= 512


def test_bad_tile_settings_are_refused() -> None:
    with pytest.raises(ValueError):
        make_tiles(1000, 1000, overlap=1.0)


def test_only_inner_chip_edges_cut_ships() -> None:
    tile = Tile(row=0, col=512, height=640, width=640)

    placed = found(0, 100, 20, 130).placed_in(tile, 1152, 1152)

    assert (placed.row_min, placed.col_min, placed.col_max) == (0, 612, 642)
    assert not placed.cut  # The top of this chip is the top of the scene.
    assert found(50, 0, 70, 30).placed_in(tile, 1152, 1152).cut
    assert found(620, 100, 640, 130).placed_in(tile, 1152, 1152).cut


def test_a_whole_ship_beats_a_more_confident_half() -> None:
    left, right = Tile(0, 0, 640, 640), Tile(0, 512, 640, 640)
    half = found(100, 630, 110, 640, confidence=0.99).placed_in(left, 1152, 1152)
    whole = found(100, 118, 110, 148, confidence=0.7).placed_in(right, 1152, 1152)

    [kept] = merge_detections([half, whole])

    assert kept == whole


def test_neighbouring_ships_are_both_kept() -> None:
    side_by_side = [found(100, 100, 130, 106), found(100, 107, 130, 113)]
    touching_boxes = [found(100, 100, 130, 120), found(112, 116, 142, 136)]

    assert len(merge_detections(side_by_side)) == 2
    assert len(merge_detections(touching_boxes)) == 2
    assert merge_detections([]) == []


def test_order_of_chips_does_not_matter() -> None:
    boxes = [found(10, 10, 30, 20), found(11, 10, 31, 20), found(12, 10, 32, 20)]

    assert merge_detections(boxes) == merge_detections(boxes[::-1])
