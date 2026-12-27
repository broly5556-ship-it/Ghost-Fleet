from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pandas as pd
import pytest

from src.config import Settings
from src.contracts import DetectorKind, PixelBox, SARDetection, SARScene
from src.geo import destination, geodesic_distance_m, pixel_to_latlon
from src.ingestion.errors import DataUnavailableError
from src.pipeline.areas import AISSource
from src.pipeline.runner import (
    COARSE_BUFFER_M,
    Coastline,
    DetectionRun,
    analyse,
    choose_coastline,
    fetch_ais,
    fixed_objects,
)
from src.vision.land_mask import DEFAULT_BUFFER_M
from tests.conftest import FakeApi, PaintScene


def _run(scene: SARScene, *places: tuple[float, float]) -> DetectionRun:
    ships = tuple(
        SARDetection(
            detection_id=str(number), scene_id=scene.scene_id, detector=DetectorKind.CFAR,
            confidence=1, pixel_box=PixelBox(row_min=0, col_min=0, row_max=1, col_max=1),
            lat=at[0], lon=at[1], corners=(at, at, at, at), length_m=80, width_m=20,
        )
        for number, at in enumerate(places)
    )  # fmt: skip
    return DetectionRun(
        scene_id=scene.scene_id,
        detector=DetectorKind.CFAR,
        coastline=Coastline(files=(), buffer_m=0),
        ships=ships,
        coastal=(),
    )


def test_platforms_are_learned_from_three_different_days(paint_scene: PaintScene) -> None:
    scene = paint_scene([])
    platform = pixel_to_latlon(scene, 500, 500)

    def on_day(day: float) -> tuple[SARScene, DetectionRun]:
        moment = scene.t_sar + timedelta(days=day)
        later = scene.model_copy(
            update={"acquisition_start_utc": moment, "acquisition_end_utc": moment}
        )
        ship = destination(*platform, 90, 1000 + 500 * day)
        return later, _run(later, platform, ship)

    [found] = fixed_objects([on_day(0), on_day(6), on_day(12)])

    assert geodesic_distance_m(found, platform) < 1
    # Three images from one day would make every anchored ship a platform.
    assert fixed_objects([on_day(0), on_day(0.1), on_day(0.2)]) == []


def test_coarse_coastline_gets_a_wider_buffer(tmp_path: Path) -> None:
    api = FakeApi(lambda *_: (200, b"{}"))

    own = choose_coastline([tmp_path / "land.geojson"], None, tmp_path)
    downloaded = choose_coastline([], None, tmp_path, api.http)

    assert own.buffer_m == DEFAULT_BUFFER_M
    assert downloaded.buffer_m == COARSE_BUFFER_M
    assert all(file.is_file() for file in downloaded.files)
    assert choose_coastline([], 300, tmp_path, api.http).buffer_m == 300


def test_detections_of_another_scene_are_refused(paint_scene: PaintScene) -> None:
    scene = paint_scene([])
    other = _run(scene.model_copy(update={"scene_id": "OTHER"}))

    with pytest.raises(ValueError, match="belong to OTHER"):
        analyse(scene, other, pd.DataFrame())
    with pytest.raises(ValueError, match="between 0 and 1"):
        analyse(scene, _run(scene), pd.DataFrame(), min_confidence=2)


def test_ais_archive_outside_its_area_is_an_error(paint_scene: PaintScene, tmp_path: Path) -> None:
    with pytest.raises(DataUnavailableError, match="no reliable reception"):
        fetch_ais(paint_scene([]), AISSource.NOAA, tmp_path, Settings())
