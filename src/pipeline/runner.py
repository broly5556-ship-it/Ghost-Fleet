"""Connects the stages: radar scenes and AIS in, one ``Analysis`` per scene out."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from src.config import Settings
from src.contracts import (
    AISPosition,
    BoundingBox,
    Contract,
    DetectorKind,
    LatLon,
    MatchResult,
    SARDetection,
    SARScene,
)
from src.ingestion.ais_client import AISProvider, GlobalFishingWatchProvider, SpireMaritimeProvider
from src.ingestion.errors import DataUnavailableError, IngestionError
from src.ingestion.http import HttpClient
from src.ingestion.mock_provider import ReplayAISProvider
from src.ingestion.open_ais import DanishAISProvider, NoaaAISProvider
from src.ingestion.sar_client import SCENE_SUFFIX
from src.logging_setup import log_event
from src.matching.classifier import GhostSettings, cross_reference, funnel
from src.matching.interpolator import positions_at
from src.matching.structures import recurring_targets, structures_from_files
from src.matching.zones import ZoneKind, Zones
from src.pipeline.areas import AISSource
from src.vision.detector import Detector, SceneDetections, detect_scene
from src.vision.land_mask import DEFAULT_BUFFER_M, LandMask, natural_earth_files

logger = logging.getLogger(__name__)

DEFAULT_LOOKBACK = timedelta(hours=12)
COARSE_BUFFER_M = 1_500.0
"""Coastal buffer for Natural Earth, whose coastline can be off by a kilometre or more."""
MIN_IMAGES_FOR_STRUCTURES = 3


class Coastline(Contract):
    """Land polygon files, and how close to them a target is too close."""

    files: tuple[Path, ...]
    buffer_m: float

    def mask(self, scene: SARScene) -> LandMask:
        return LandMask.for_scene(scene, self.files, self.buffer_m)


class DetectionRun(Contract):
    """The ships found in one scene and how they were found, as stored in detections.json."""

    scene_id: str
    detector: DetectorKind
    coastline: Coastline
    ships: tuple[SARDetection, ...]
    coastal: tuple[SARDetection, ...]

    @property
    def detections(self) -> SceneDetections:
        return SceneDetections(self.ships, self.coastal)


@dataclass(frozen=True)
class Analysis:
    """Everything known about one scene. Exporters and the map read from this."""

    scene: SARScene
    detection_run: DetectionRun
    ais: pd.DataFrame
    positions: dict[str, AISPosition]
    """Where each AIS ship was at ``t_SAR``, by MMSI."""
    results: list[MatchResult]
    land: LandMask
    zones: Zones

    @property
    def funnel(self) -> dict[str, int]:
        return funnel(self.detection_run.detections, self.results)

    @property
    def hulls(self) -> dict[str, SARDetection]:
        run = self.detection_run
        return {hull.detection_id: hull for hull in (*run.ships, *run.coastal)}


def choose_coastline(
    files: Sequence[Path],
    buffer_m: float | None,
    download_dir: Path,
    http: HttpClient | None = None,
) -> Coastline:
    """Use the given land polygons, or download Natural Earth and keep more distance from it."""
    if files:
        return Coastline(
            files=tuple(files), buffer_m=DEFAULT_BUFFER_M if buffer_m is None else buffer_m
        )
    coarse = Coastline(
        files=tuple(natural_earth_files(download_dir, http)),
        buffer_m=COARSE_BUFFER_M if buffer_m is None else buffer_m,
    )
    log_event(logger, logging.WARNING, "coarse_coastline_used", buffer_m=coarse.buffer_m)
    return coarse


def live_ais_provider(source: AISSource, data_dir: Path, settings: Settings) -> AISProvider:
    match source:
        case AISSource.GFW:
            return GlobalFishingWatchProvider.from_settings(settings)
        case AISSource.SPIRE:
            return SpireMaritimeProvider.from_settings(settings)
        case AISSource.NOAA:
            return NoaaAISProvider(data_dir / "ais_raw")
        case AISSource.DMA:
            return DanishAISProvider(data_dir / "ais_raw")


def fetch_ais(
    scene: SARScene,
    source: AISSource,
    data_dir: Path,
    settings: Settings,
    lookback: timedelta = DEFAULT_LOOKBACK,
) -> pd.DataFrame:
    """AIS around a scene, from disk if it was fetched before.

    The disk is tried first on its own, so that replaying needs neither keys nor a network.
    """
    cache = data_dir / "ais" / source
    try:
        return ReplayAISProvider(cache).fetch_for_scene(scene, lookback=lookback)
    except DataUnavailableError:
        live = live_ais_provider(source, data_dir, settings)
        return ReplayAISProvider(cache, live).fetch_for_scene(scene, lookback=lookback)


def find_scenes(paths: Sequence[Path]) -> list[Path]:
    """Expand folders into the ``.scene.json`` files they hold."""
    found: list[Path] = []
    for path in paths:
        inside = sorted(path.glob(f"*{SCENE_SUFFIX}")) if path.is_dir() else [path]
        if not inside or not inside[0].name.endswith(SCENE_SUFFIX):
            raise IngestionError(f"{path} is not a {SCENE_SUFFIX} file or a folder holding some")
        found += inside
    return list(dict.fromkeys(found))


def detect(scene: SARScene, detector: Detector, coastline: Coastline) -> DetectionRun:
    found = detect_scene(scene, detector, coastline.mask(scene))
    return DetectionRun(
        scene_id=scene.scene_id,
        detector=detector.kind,
        coastline=coastline,
        ships=found.ships,
        coastal=found.coastal,
    )


def fixed_objects(
    runs: Sequence[tuple[SARScene, DetectionRun]], files: Sequence[Path] = ()
) -> list[LatLon]:
    """Known platforms, plus whatever stays in one spot over images from three or more days."""
    known = structures_from_files(files)
    by_day: dict[date, list[SARDetection]] = {}
    for scene, run in runs:
        by_day.setdefault(scene.t_sar.date(), []).extend(run.ships)
    if len(by_day) < MIN_IMAGES_FOR_STRUCTURES:
        return known
    recurring = recurring_targets(list(by_day.values()), MIN_IMAGES_FOR_STRUCTURES)
    log_event(logger, logging.INFO, "recurring_targets_found", count=len(recurring))
    return known + recurring


def load_zones(mpa: Sequence[Path], eez: Sequence[Path], near: BoundingBox) -> Zones:
    return Zones.from_files({ZoneKind.MPA: mpa, ZoneKind.EEZ: eez}, near=near)


def analyse(
    scene: SARScene,
    run: DetectionRun,
    ais: pd.DataFrame,
    zones: Zones | None = None,
    structures: Sequence[LatLon] = (),
    min_confidence: float | None = None,
) -> Analysis:
    """Compare the ships found in a scene with AIS."""
    if run.scene_id != scene.scene_id:
        raise ValueError(f"these detections belong to {run.scene_id}, not to {scene.scene_id}")
    settings = GhostSettings()
    if min_confidence is not None:
        if not (math.isfinite(min_confidence) and 0 <= min_confidence <= 1):
            raise ValueError("the minimum confidence must be between 0 and 1")
        settings = GhostSettings(min_confidence=dict.fromkeys(DetectorKind, min_confidence))
    zones = zones or Zones()
    land = run.coastline.mask(scene)
    results = cross_reference(
        scene, run.detections, ais, land, zones=zones, structures=structures, settings=settings
    )
    positions = positions_at(ais, scene.t_sar, settings.dark_after)
    return Analysis(
        scene=scene,
        detection_run=run,
        ais=ais,
        positions={position.mmsi: position for position in positions},
        results=results,
        land=land,
        zones=zones,
    )
