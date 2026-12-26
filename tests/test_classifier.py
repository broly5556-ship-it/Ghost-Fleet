"""Verdicts on scenes where the truth is known, from single ships to a crowded sea."""

from __future__ import annotations

import logging
from collections import Counter
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Polygon, box

from src.contracts import (
    GHOST_CATEGORIES,
    DetectorKind,
    LatLon,
    MatchCategory,
    MatchResult,
    PixelBox,
    Reason,
    SARDetection,
    SARScene,
)
from src.geo import (
    KNOT_MPS,
    SENTINEL1_INCIDENCE_DEG,
    destination,
    geodesic_distance_m,
    latlon_to_pixel,
    pixel_to_latlon,
    project,
    sar_azimuth_shift_m,
    sentinel1_heading_deg,
)
from src.ingestion.ais_client import normalize_ais
from src.ingestion.mock_provider import ReplayAISProvider, generate_synthetic_dataset
from src.matching.classifier import GhostSettings, RiskWeights, cross_reference, risk_factors
from src.matching.zones import Zone, ZoneKind, Zones
from src.vision.cfar_detector import CfarDetector
from src.vision.detector import SceneDetections, detect_scene
from src.vision.land_mask import LandMask
from tests.conftest import PaintedShip, PaintScene

LEGAL, GHOST = MatchCategory.MATCHED_LEGAL, MatchCategory.SUSPECTED_GHOST
DARK, UNSURE = MatchCategory.DARK_EVENT_CORROBORATED, MatchCategory.INCONCLUSIVE


@pytest.fixture
def scene(paint_scene: PaintScene) -> SARScene:
    return paint_scene([])


def hull(scene: SARScene, name: str, at: LatLon, **changes: Any) -> SARDetection:
    row, col = latlon_to_pixel(scene, *at)
    values: dict[str, Any] = {
        "detection_id": name, "scene_id": scene.scene_id, "detector": DetectorKind.CFAR,
        "confidence": 0.99, "lat": at[0], "lon": at[1], "corners": (at, at, at, at),
        "pixel_box": PixelBox(row_min=row - 1, col_min=col - 1, row_max=row + 1, col_max=col + 1),
        "length_m": 100, "width_m": 20,
    }  # fmt: skip
    return SARDetection.model_validate(values | changes)


def seen(*hulls: SARDetection) -> SceneDetections:
    return SceneDetections(
        ships=tuple(h for h in hulls if not h.on_land),
        coastal=tuple(h for h in hulls if h.on_land),
    )


def voyage(
    scene: SARScene, mmsi: int, at: LatLon, minutes: tuple[float, ...],
    sog: float = 0, cog: float = 0,
) -> list[dict[str, Any]]:  # fmt: skip
    """AIS positions of a ship that sails straight and is at ``at`` when the image is taken."""
    return [
        {
            "mmsi": str(mmsi), "timestamp_utc": scene.t_sar + timedelta(minutes=minute),
            "sog_knots": sog, "cog_deg": cog,
            **dict(
                zip(("lat", "lon"), destination(*at, cog, sog * KNOT_MPS * 60 * minute),
                    strict=True)
            ),
        }
        for minute in minutes
    ]  # fmt: skip


def table(*voyages: list[dict[str, Any]], source: str = "test") -> pd.DataFrame:
    return normalize_ais(pd.DataFrame([ping for voyage in voyages for ping in voyage]), source)


def drawn_at(at: LatLon, sog: float, cog: float, scene: SARScene) -> LatLon:
    heading = sentinel1_heading_deg(scene.orbit_direction, at[0])
    return destination(
        *at, heading, sar_azimuth_shift_m(sog, cog, heading, SENTINEL1_INCIDENCE_DEG)
    )


def by_hull(results: list[MatchResult]) -> dict[str, MatchResult]:
    return {result.detection_id: result for result in results if result.detection_id}


# --- The four scenarios of the specification, from radar pixels to verdict -------------------


def _detect_and_match(
    paint: PaintScene, ships: list[LatLon], scene: SARScene, *voyages: list[dict[str, Any]]
) -> list[MatchResult]:
    painted = paint([PaintedShip(*latlon_to_pixel(scene, *at)) for at in ships])
    ais = table(*voyages) if voyages else normalize_ais(pd.DataFrame(), "test")
    open_ocean = LandMask(Polygon(), painted.crs)
    return cross_reference(painted, detect_scene(painted, CfarDetector(), open_ocean), ais)


def test_a_stationary_legal_ship(paint_scene: PaintScene, scene: SARScene) -> None:
    at = pixel_to_latlon(scene, 400, 500)

    [result] = _detect_and_match(paint_scene, [at], scene, voyage(scene, 200000001, at, (-3, 3)))

    assert (result.category, result.mmsi) == (LEGAL, "200000001")
    assert result.distance_m is not None and result.distance_m < 20


def test_b_fast_ship_with_ten_minutes_of_ais_lag(paint_scene: PaintScene, scene: SARScene) -> None:
    at, sog, cog = pixel_to_latlon(scene, 600, 500), 22.0, 80.0
    drawn = drawn_at(at, sog, cog, scene)
    late = voyage(scene, 200000001, at, (-10,), sog, cog)

    [result] = _detect_and_match(paint_scene, [drawn], scene, late)

    assert (result.category, result.mmsi) == (LEGAL, "200000001")
    assert result.distance_m is not None and result.distance_m < 20
    # Comparing the hull with the last AIS position, as it was sent, would have failed.
    assert geodesic_distance_m((late[0]["lat"], late[0]["lon"]), drawn) > 6_000


def test_c_two_ships_passing_close_together(paint_scene: PaintScene, scene: SARScene) -> None:
    """They cross 600 m apart. Going by the last AIS positions they would be swapped."""
    first = pixel_to_latlon(scene, 500, 500)
    second = destination(*first, 0, 600)
    courses = {200000001: (first, 12, 90), 200000002: (second, 12, 270)}
    drawn = [drawn_at(*course, scene) for course in courses.values()]
    ais = [voyage(scene, mmsi, at, (-6,), sog, cog) for mmsi, (at, sog, cog) in courses.items()]

    results = _detect_and_match(paint_scene, drawn, scene, *ais)

    assert [result.category for result in results] == [LEGAL, LEGAL]
    assert {result.mmsi for result in results} == {"200000001", "200000002"}
    for result in results:
        assert result.distance_m is not None and result.distance_m < 25


def test_d_dark_vessel_without_any_ais(paint_scene: PaintScene, scene: SARScene) -> None:
    [result] = _detect_and_match(paint_scene, [pixel_to_latlon(scene, 700, 300)], scene)

    assert result.category is GHOST


# --- Whole scenes ----------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [7, 1, 2])
def test_practice_scene_is_judged_without_a_single_mistake(
    tmp_path: Path, seed: int, caplog: pytest.LogCaptureFixture
) -> None:
    dataset = generate_synthetic_dataset(tmp_path, seed)
    scene, land = dataset.scene, LandMask.for_scene(dataset.scene, [dataset.land_path])
    detections = detect_scene(scene, CfarDetector(), land)
    ais = ReplayAISProvider(tmp_path).fetch_for_scene(scene, lookback=timedelta(hours=11))
    caplog.set_level(logging.INFO)

    results = cross_reference(scene, detections, ais, land)

    places = {h.detection_id: (h.lat, h.lon) for h in (*detections.ships, *detections.coastal)}
    verdicts = by_hull(results)
    explained = set()
    for vessel in dataset.truth.vessels:
        if vessel.apparent_lat is None or vessel.apparent_lon is None or not vessel.in_scene:
            continue
        drawn = (vessel.apparent_lat, vessel.apparent_lon)
        nearest = min(places, key=lambda name: geodesic_distance_m(places[name], drawn))
        verdict = verdicts[nearest]
        assert verdict.category is vessel.expected_category, vessel.name
        assert (verdict.mmsi or verdict.dark_event_mmsi) == vessel.mmsi, vessel.name
        explained.add(nearest)
    leftovers = [v for name, v in verdicts.items() if name not in explained]
    assert {v.reason for v in leftovers} == {Reason.COASTAL}
    assert [r.reason for r in results if r.category is MatchCategory.AIS_ONLY] == [
        Reason.OUTSIDE_IMAGE
    ]
    [funnel] = [r.getMessage() for r in caplog.records if "ghost_funnel" in r.getMessage()]
    assert "raw=14 after_land_mask=11 matched=7 inconclusive=3 ghosts=4 dark_events=1" in funnel


@pytest.mark.parametrize("seed", range(5))
def test_crowded_sea(scene: SARScene, seed: int) -> None:
    """40 ships on AIS and 10 without, as close as 600 m, in 11.5 x 11.5 km."""
    rng = np.random.default_rng(seed)
    spots: list[tuple[float, float]] = []
    while len(spots) < 50:
        spot = tuple(rng.uniform(20, 1132, 2))
        if all(np.hypot(spot[0] - a, spot[1] - b) > 60 for a, b in spots):
            spots.append(spot)
    hulls, voyages = [], []
    for number, spot in enumerate(spots):
        drawn = pixel_to_latlon(scene, *spot)
        hulls.append(hull(scene, str(number), destination(*drawn, rng.uniform(0, 360), 40)))
        if number < 40:
            sog, cog = rng.uniform(0, 20), rng.uniform(0, 359)
            shift = geodesic_distance_m(drawn, drawn_at(drawn, sog, cog, scene))
            at = min(
                (destination(*drawn, bearing, shift) for bearing in
                 (sentinel1_heading_deg(scene.orbit_direction, drawn[0]) + turn
                  for turn in (0, 180))),
                key=lambda p: geodesic_distance_m(drawn_at(p, sog, cog, scene), drawn),
            )  # fmt: skip
            minutes = (-rng.uniform(1, 10), rng.uniform(1, 10))[: rng.integers(1, 3)]
            voyages.append(voyage(scene, 200000000 + number, at, minutes, sog, cog))

    verdicts = by_hull(cross_reference(scene, seen(*hulls), table(*voyages)))

    for number in range(40):
        assert verdicts[str(number)].mmsi == str(200000000 + number)
    assert all(verdicts[str(number)].category is GHOST for number in range(40, 50))


# --- Ships that went dark --------------------------------------------------------------------


def test_silent_ship_is_linked_to_the_nearest_unexplained_hull_only(scene: SARScene) -> None:
    at = pixel_to_latlon(scene, 500, 500)
    near, far = destination(*at, 90, 1_000), destination(*at, 90, 3_000)
    silent = voyage(scene, 200000009, at, (-300, -240, -180), 0, 0)

    verdicts = by_hull(
        cross_reference(scene, seen(hull(scene, "far", far), hull(scene, "near", near)),
                        table(silent))
    )  # fmt: skip

    assert verdicts["far"].category is GHOST
    assert verdicts["near"].category is DARK
    assert verdicts["near"].dark_event_mmsi == "200000009"
    assert verdicts["near"].ais_gap_minutes == pytest.approx(180)
    assert verdicts["near"].risk_factors["went_dark"] == 20


@pytest.mark.parametrize(
    ("minutes", "sog"),
    [
        pytest.param((-300, -180), 20, id="sailed out of the area"),
        pytest.param((-180, 90), 0, id="too far away to be this hull"),
    ],
)
def test_other_silent_ships_are_not_blamed(
    scene: SARScene, minutes: tuple[float, ...], sog: float
) -> None:
    at = pixel_to_latlon(scene, 500, 500)
    start = destination(*at, 90, 6_000) if not sog else at
    pings = voyage(scene, 200000009, start, minutes)
    for ping in pings:
        ping.update(sog_knots=sog, cog_deg=90)

    [result] = cross_reference(scene, seen(hull(scene, "h", at)), table(pings))

    assert result.category is GHOST


# --- Hulls that may have an innocent explanation ---------------------------------------------


def test_harmless_explanations_come_before_accusations(scene: SARScene) -> None:
    at = {n: pixel_to_latlon(scene, 150 * n, 500) for n in range(1, 7)}
    legal = voyage(scene, 200000001, at[4], (-1, 1))
    late = voyage(scene, 200000002, at[6], (-25,), 12, 90)  # could be 9 km off by now

    verdicts = by_hull(
        cross_reference(
            scene,
            seen(
                hull(scene, "pier", at[1], on_land=True),
                hull(scene, "wave", at[2], confidence=0.6),
                hull(scene, "platform", destination(*at[3], 0, 60)),
                hull(scene, "legal", at[4], length_m=300),
                hull(scene, "its bow", destination(*at[4], 90, 180), length_m=80),
                hull(scene, "late", destination(*at[6], 0, 2_000)),
            ),
            table(legal, late),
            structures=[at[3]],
        )
    )

    assert verdicts.pop("legal").category is LEGAL
    assert {v.category for v in verdicts.values()} == {UNSURE}
    assert {name: v.reason for name, v in verdicts.items()} == {
        "pier": Reason.COASTAL,
        "wave": Reason.LOW_CONFIDENCE,
        "platform": Reason.FIXED_STRUCTURE,
        "its bow": Reason.BESIDE_MATCHED_SHIP,
        "late": Reason.POSSIBLE_AIS_MATCH,
    }


def test_one_late_ship_excuses_one_hull(scene: SARScene) -> None:
    at = pixel_to_latlon(scene, 500, 500)
    late = voyage(scene, 200000002, at, (-25,), 12, 90)
    hulls = [hull(scene, str(m), destination(*at, 0, m)) for m in (2_000, 3_000, 4_000)]

    verdicts = by_hull(cross_reference(scene, seen(*hulls), table(late)))

    assert Counter(v.category for v in verdicts.values()) == {UNSURE: 1, GHOST: 2}
    assert verdicts["2000"].category is UNSURE


def test_doubtful_targets_do_not_take_a_ships_ais(scene: SARScene) -> None:
    at = pixel_to_latlon(scene, 500, 500)

    verdicts = by_hull(
        cross_reference(
            scene,
            seen(hull(scene, "wave", at, confidence=0.5),
                 hull(scene, "ship", destination(*at, 0, 300))),
            table(voyage(scene, 200000001, at, (-1, 1))),
        )
    )  # fmt: skip

    assert verdicts["ship"].category is LEGAL
    assert verdicts["wave"].reason is Reason.LOW_CONFIDENCE


def test_yolo_confidence_has_its_own_threshold(scene: SARScene) -> None:
    ship = hull(scene, "h", pixel_to_latlon(scene, 500, 500), confidence=0.4)
    nothing = normalize_ais(pd.DataFrame(), "test")

    [cfar] = cross_reference(scene, seen(ship), nothing)
    yolo = ship.model_copy(update={"detector": DetectorKind.YOLO})
    [other] = cross_reference(scene, seen(yolo), nothing)

    assert (cfar.category, other.category) == (UNSURE, GHOST)


# --- AIS ships without a hull ----------------------------------------------------------------


def test_ais_ships_without_a_hull_say_why(paint_scene: PaintScene) -> None:
    scene = paint_scene([], nodata_columns=200)
    x, y = project(*pixel_to_latlon(scene, 1000, 1000), scene.crs)
    land = LandMask(box(x - 200, y - 200, x + 200, y + 200), scene.crs)
    places = {
        200000001: pixel_to_latlon(scene, 500, 500),
        200000002: pixel_to_latlon(scene, 500, 100),
        200000003: pixel_to_latlon(scene, -50, 500),
        200000004: pixel_to_latlon(scene, 1000, 1000),
    }
    ais = table(*(voyage(scene, mmsi, at, (-1, 1)) for mmsi, at in places.items()))

    results = cross_reference(scene, seen(), ais, land)

    assert {r.mmsi: r.reason for r in results} == {
        "200000001": Reason.NOT_SEEN,
        "200000002": Reason.OUTSIDE_IMAGE,  # the empty border of the image
        "200000003": Reason.OUTSIDE_IMAGE,
        "200000004": Reason.COASTAL,
    }


def test_empty_ais_is_pointed_out(scene: SARScene, caplog: pytest.LogCaptureFixture) -> None:
    ship = hull(scene, "h", pixel_to_latlon(scene, 500, 500))

    cross_reference(scene, seen(ship), normalize_ais(pd.DataFrame(), "test"))

    assert "no_ais_near_scene" in caplog.text


# --- Score -----------------------------------------------------------------------------------


def test_score_runs_from_0_to_100(scene: SARScene) -> None:
    at = pixel_to_latlon(scene, 500, 500)
    worst = hull(scene, "h", at, confidence=1, length_m=200, distance_to_shore_m=None)
    least = hull(scene, "h", at, confidence=0, length_m=10, distance_to_shore_m=0)
    everything = set(ZoneKind)

    assert sum(RiskWeights().model_dump().values()) == 100
    assert sum(risk_factors(worst, True, everything, GhostSettings()).values()) == 100
    assert risk_factors(least, False, set(), GhostSettings()) == {}


def test_each_factor_is_shown(scene: SARScene) -> None:
    at = pixel_to_latlon(scene, 500, 500)
    ship = hull(scene, "h", at, confidence=0.96, length_m=32.5, distance_to_shore_m=11_112)
    reserve = Zones(
        [Zone(ZoneKind.MPA, "Reserve", box(at[1] - 1, at[0] - 1, at[1] + 1, at[0] + 1))]
    )

    [result] = cross_reference(
        scene, seen(ship), normalize_ais(pd.DataFrame(), "test"), zones=reserve
    )

    assert result.risk_factors == {
        "confidence": 24, "length": 10, "distance_from_shore": 7.5, "protected_area": 15,
    }  # fmt: skip
    assert result.ghost_risk_score == 56.5
    assert result.zones == ("MPA: Reserve",)


@pytest.mark.parametrize(
    ("source", "shore_m", "halved"),
    [("noaa", 100_000, True), ("noaa", 50_000, False), ("gfw", 100_000, False)],
)
def test_silence_beyond_shore_receivers_counts_for_less(
    scene: SARScene, source: str, shore_m: float, halved: bool
) -> None:
    at = pixel_to_latlon(scene, 500, 500)
    other = voyage(scene, 200000001, destination(*at, 0, 5_000), (-1, 1))
    ship = hull(scene, "h", at, distance_to_shore_m=shore_m)

    ghost = cross_reference(scene, seen(ship), table(other, source=source))[0]

    assert ghost.category in GHOST_CATEGORIES
    assert ghost.ghost_risk_score == pytest.approx(59.8 / (2 if halved else 1), abs=0.1)
    assert ("beyond_ais_reception" in ghost.risk_factors) is halved
