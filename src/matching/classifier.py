"""A verdict for every radar hull and every AIS ship, and a risk score for suspected ghosts."""

from __future__ import annotations

import logging
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pandas as pd
import rasterio
from pydantic import Field

from src.contracts import (
    GHOST_CATEGORIES,
    BoundingBox,
    Contract,
    DetectorKind,
    LatLon,
    MatchCategory,
    MatchResult,
    Reason,
    SARDetection,
    SARScene,
)
from src.geo import KNOT_MPS, destination, latlon_to_pixel, pad_bbox, project
from src.ingestion.ais_client import DEFAULT_MARGIN_M
from src.ingestion.open_ais import SHORE_BASED_SOURCES, SHORE_RECEPTION_M
from src.logging_setup import log_event
from src.matching.interpolator import positions_at
from src.matching.matcher import (
    FloatArray,
    MatchSettings,
    RadarTrack,
    assign,
    distances_m,
    match,
    on_radar,
)
from src.matching.zones import ZoneKind, Zones
from src.vision.detector import SceneDetections
from src.vision.land_mask import LandMask

logger = logging.getLogger(__name__)


class RiskWeights(Contract):
    """Most points each factor can add. They total 100."""

    confidence: float = 25.0
    length: float = 20.0
    distance_from_shore: float = 15.0
    went_dark: float = 20.0
    protected_area: float = 15.0
    economic_zone: float = 5.0


class GhostSettings(Contract):
    """What it takes to call an unmatched hull a suspected ghost."""

    min_confidence: Mapping[DetectorKind, float] = {
        DetectorKind.CFAR: 0.9,
        DetectorKind.YOLO: 0.25,
    }
    """Per detector, because their confidences do not mean the same."""
    dark_after: timedelta = timedelta(minutes=60)
    """Silence longer than this before ``t_SAR`` is a dark event, not just a late position."""
    structure_margin_m: float = 50.0
    max_dark_distance_m: float = 25_000.0
    small_boat_m: float = 15.0
    large_ship_m: float = 50.0
    """Between these lengths the risk rises: small boats often need no AIS, large ships do."""
    far_from_shore_m: float = 22_224.0
    """12 nautical miles, the edge of territorial waters."""
    weights: RiskWeights = Field(default_factory=RiskWeights)
    matching: MatchSettings = Field(default_factory=MatchSettings)


@dataclass(frozen=True)
class _SilentShip:
    mmsi: str
    last_seen: LatLon
    gap: timedelta
    reach_m: float


def cross_reference(
    scene: SARScene,
    detections: SceneDetections,
    ais: pd.DataFrame,
    land: LandMask | None = None,
    zones: Zones | None = None,
    structures: Sequence[LatLon] = (),
    settings: GhostSettings | None = None,
    ais_area: BoundingBox | None = None,
) -> list[MatchResult]:
    """Compare the hulls on radar with the ships on AIS.

    ``ais`` must cover the scene plus a margin around ``t_SAR``. To find ships that switched
    AIS off, fetch it with a ``lookback`` of several hours. ``ais_area`` is the area it was
    fetched for, by default the scene and the standard margin. ``structures`` are the places of
    platforms, turbines and other fixed objects (see ``structures.py``).

    Results are ordered: ghosts first by risk, then the other hulls, then AIS ships without one.
    """
    settings = settings or GhostSettings()
    zones = zones or Zones()
    ais_area = ais_area or pad_bbox(scene.bounds_wgs84, DEFAULT_MARGIN_M)
    tracks = [
        on_radar(scene, position, settings.matching)
        for position in positions_at(ais, scene.t_sar, settings.dark_after)
    ]

    if ais.empty:
        # Possible on the open ocean, but it is also what a failed AIS download looks like.
        log_event(logger, logging.WARNING, "no_ais_near_scene", scene=scene.scene_id)

    clear: list[SARDetection] = []
    doubtful: list[SARDetection] = []
    for hull in detections.ships:
        sure = hull.confidence >= settings.min_confidence[hull.detector]
        (clear if sure else doubtful).append(hull)
    coastal = list(detections.coastal)

    # Clear hulls choose first. Otherwise a bright wave or a pier that happens to be nearer could
    # take a ship's AIS position, and the ship itself would be reported as a ghost.
    results: list[MatchResult] = []
    unpaired: list[SARDetection] = []
    matched: list[tuple[SARDetection, RadarTrack]] = []
    for group in (clear, doubtful, coastal):
        pairs = match(scene, group, tracks)
        for index, hull in enumerate(group):
            if index not in pairs:
                unpaired.append(hull)
                continue
            column, distance = pairs[index]
            matched.append((hull, tracks[column]))
            results.append(_matched(hull, tracks[column], distance))
        used = {column for column, _ in pairs.values()}
        tracks = [track for column, track in enumerate(tracks) if column not in used]

    reasons = _doubts(scene, unpaired, matched, tracks, structures, settings)
    suspects = [hull for hull in unpaired if hull.detection_id not in reasons]
    silent = _silent_ships(ais, scene, ais_area, settings)
    dark = _blame(scene, suspects, silent)
    out_of_range = not ais.empty and set(ais["source"].unique()) <= SHORE_BASED_SOURCES
    ghosts = [
        _ghost(hull, dark.get(index), zones, settings, shore_based_ais=out_of_range)
        for index, hull in enumerate(suspects)
    ]
    ghosts.sort(key=lambda ghost: (-(ghost.ghost_risk_score or 0), ghost.detection_id or ""))
    inconclusive = [
        MatchResult(
            scene_id=scene.scene_id,
            category=MatchCategory.INCONCLUSIVE,
            detection_id=hull.detection_id,
            reason=reasons[hull.detection_id],
        )
        for hull in unpaired
        if hull.detection_id in reasons
    ]
    unseen = _unseen(scene, tracks, land)
    results = [*ghosts, *results, *inconclusive, *unseen]
    log_event(
        logger, logging.INFO, "ghost_funnel", scene=scene.scene_id, **funnel(detections, results)
    )
    return results


def _matched(hull: SARDetection, track: RadarTrack, distance: float) -> MatchResult:
    return MatchResult(
        scene_id=hull.scene_id,
        category=MatchCategory.MATCHED_LEGAL,
        detection_id=hull.detection_id,
        mmsi=track.ais.mmsi,
        ais_lat_at_t_sar=track.ais.lat,
        ais_lon_at_t_sar=track.ais.lon,
        distance_m=distance,
        match_radius_m=track.match_radius_m,
    )


def _doubts(
    scene: SARScene,
    hulls: Sequence[SARDetection],
    matched: Sequence[tuple[SARDetection, RadarTrack]],
    tracks: Sequence[RadarTrack],
    structures: Sequence[LatLon],
    settings: GhostSettings,
) -> dict[str, Reason]:
    """Find a harmless explanation for unmatched hulls, by detection ID."""
    reasons: dict[str, Reason] = {}
    for hull in hulls:
        if hull.on_land:
            reasons[hull.detection_id] = Reason.COASTAL
        elif hull.confidence < settings.min_confidence[hull.detector]:
            reasons[hull.detection_id] = Reason.LOW_CONFIDENCE

    remaining = [hull for hull in hulls if hull.detection_id not in reasons]
    for hull, row in zip(remaining, _gaps(scene, remaining, structures), strict=True):
        if (row < settings.structure_margin_m + hull.length_m / 2).any():
            reasons[hull.detection_id] = Reason.FIXED_STRUCTURE

    remaining = [hull for hull in remaining if hull.detection_id not in reasons]
    if remaining and matched:
        gaps = _gaps(scene, remaining, [(hull.lat, hull.lon) for hull, _ in matched])
        sizes = [max(hull.length_m, track.ais.vessel_length_m or 0) for hull, track in matched]
        for hull, row in zip(remaining, gaps, strict=True):
            # A large ship can show up as two bright ends with a dark deck between them.
            if (row < np.array(sizes) / 2 + hull.length_m / 2).any():
                reasons[hull.detection_id] = Reason.BESIDE_MATCHED_SHIP

    # Each late AIS position can explain one hull at most.
    remaining = [hull for hull in remaining if hull.detection_id not in reasons]
    for index in match(scene, remaining, tracks, reach=True):
        reasons[remaining[index].detection_id] = Reason.POSSIBLE_AIS_MATCH
    return reasons


def _gaps(scene: SARScene, hulls: Sequence[SARDetection], places: Sequence[LatLon]) -> FloatArray:
    return distances_m([(hull.lat, hull.lon) for hull in hulls], places, scene.crs)


def _silent_ships(
    ais: pd.DataFrame, scene: SARScene, area: BoundingBox, settings: GhostSettings
) -> list[_SilentShip]:
    """Ships last heard long before the pass that should still have been in the area."""
    earlier = ais[ais["timestamp_utc"] <= pd.Timestamp(scene.t_sar)]
    last_heard = earlier.sort_values("timestamp_utc").groupby("mmsi", sort=True).tail(1)
    heard_since = set(
        ais.loc[
            (ais["timestamp_utc"] - pd.Timestamp(scene.t_sar)).abs() <= settings.dark_after, "mmsi"
        ]
    )
    ships = []
    for row in last_heard.sort_values("mmsi").to_dict("records"):
        if row["mmsi"] in heard_since:
            continue
        gap = scene.t_sar - row["timestamp_utc"].to_pydatetime()
        at = (float(row["lat"]), float(row["lon"]))
        speed, course = float(row["sog_knots"]), float(row["cog_deg"])
        travelled = 0.0 if math.isnan(speed) else speed * KNOT_MPS * gap.total_seconds()
        if travelled and not math.isnan(course):
            lat, lon = destination(*at, course, travelled)
            if not (area.south <= lat <= area.north and area.west <= lon <= area.east):
                continue  # It was on its way out of the area AIS was fetched for.
        reach = min(2_000.0 + travelled, settings.max_dark_distance_m)
        ships.append(_SilentShip(str(row["mmsi"]), at, gap, reach))
    return ships


def _blame(
    scene: SARScene, hulls: Sequence[SARDetection], silent: Sequence[_SilentShip]
) -> dict[int, _SilentShip]:
    """Link each silent ship to at most one hull it could have become."""
    distances = _gaps(scene, hulls, [ship.last_seen for ship in silent])
    return {row: silent[col] for row, col in assign(distances, [ship.reach_m for ship in silent])}


def _ghost(
    hull: SARDetection,
    dark: _SilentShip | None,
    zones: Zones,
    settings: GhostSettings,
    shore_based_ais: bool,
) -> MatchResult:
    inside = zones.at(hull.lat, hull.lon)
    factors = risk_factors(
        hull,
        went_dark=dark is not None,
        zone_kinds={zone.kind for zone in inside},
        settings=settings,
        shore_based_ais=shore_based_ais,
    )
    return MatchResult(
        scene_id=hull.scene_id,
        category=(MatchCategory.DARK_EVENT_CORROBORATED if dark else MatchCategory.SUSPECTED_GHOST),
        detection_id=hull.detection_id,
        dark_event_mmsi=dark.mmsi if dark else None,
        ais_gap_minutes=dark.gap.total_seconds() / 60 if dark else None,
        ghost_risk_score=round(math.fsum(factors.values()), 1),
        risk_factors=factors,
        zones=tuple(f"{zone.kind}: {zone.name}" for zone in inside),
    )


def risk_factors(
    hull: SARDetection,
    went_dark: bool,
    zone_kinds: set[ZoneKind],
    settings: GhostSettings,
    shore_based_ais: bool = False,
) -> dict[str, float]:
    """Points for each reason to look closer. They add up to a score from 0 to 100.

    The score ranks leads. It is not the probability that a ship is breaking the law.
    """
    weights = settings.weights
    size = (hull.length_m - settings.small_boat_m) / (settings.large_ship_m - settings.small_boat_m)
    # No land within reach of the coastline search means the open ocean.
    shore_m = math.inf if hull.distance_to_shore_m is None else hull.distance_to_shore_m
    factors = {
        "confidence": weights.confidence * hull.confidence,
        "length": weights.length * min(max(size, 0), 1),
        "distance_from_shore": weights.distance_from_shore
        * min(shore_m / settings.far_from_shore_m, 1),
        "went_dark": weights.went_dark * went_dark,
        "protected_area": weights.protected_area * (ZoneKind.MPA in zone_kinds),
        "economic_zone": weights.economic_zone * (ZoneKind.EEZ in zone_kinds),
    }
    if shore_based_ais and shore_m > SHORE_RECEPTION_M:
        # Receivers on land may simply not have heard it.
        factors["beyond_ais_reception"] = -sum(factors.values()) / 2
    return {name: round(points, 1) for name, points in factors.items() if points}


def _unseen(
    scene: SARScene, tracks: Sequence[RadarTrack], land: LandMask | None
) -> list[MatchResult]:
    results = []
    with rasterio.open(scene.raster_path) as raster:
        for track in tracks:
            row, col = latlon_to_pixel(scene, *track.apparent)
            inside = 0 <= row < scene.height and 0 <= col < scene.width
            if inside:
                window = rasterio.windows.Window(int(col), int(row), 1, 1)
                inside = bool(np.isfinite(raster.read(1, window=window)).all())
            reason = Reason.NOT_SEEN if inside else Reason.OUTSIDE_IMAGE
            if inside and land is not None:
                shore = land.distance_m(*project(*track.apparent, land.crs))
                if shore is not None and shore <= land.buffer_m:
                    reason = Reason.COASTAL
            results.append(
                MatchResult(
                    scene_id=scene.scene_id,
                    category=MatchCategory.AIS_ONLY,
                    mmsi=track.ais.mmsi,
                    ais_lat_at_t_sar=track.ais.lat,
                    ais_lon_at_t_sar=track.ais.lon,
                    reason=reason,
                )
            )
    return results


def funnel(detections: SceneDetections, results: Sequence[MatchResult]) -> dict[str, int]:
    """How many targets are left after each step."""
    counts = Counter(result.category for result in results)
    return {
        "raw": len(detections.ships) + len(detections.coastal),
        "after_land_mask": len(detections.ships),
        "matched": counts[MatchCategory.MATCHED_LEGAL],
        "inconclusive": counts[MatchCategory.INCONCLUSIVE],
        "ghosts": sum(counts[category] for category in GHOST_CATEGORIES),
        "dark_events": counts[MatchCategory.DARK_EVENT_CORROBORATED],
        "ais_only": counts[MatchCategory.AIS_ONLY],
    }
