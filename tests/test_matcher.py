from __future__ import annotations

import itertools

import numpy as np
import pytest

from src.contracts import AISPosition, OrbitDirection, PositionMethod
from src.geo import geodesic_distance_m, sentinel1_heading_deg
from src.ingestion.mock_provider import SyntheticDataset
from src.matching.matcher import MatchSettings, assign, distances_m, on_radar


def ais(**changes: object) -> AISPosition:
    values: dict[str, object] = {
        "mmsi": "200000001", "lat": -1.8, "lon": -92.2, "sog_knots": 0.0, "cog_deg": 0.0,
        "method": PositionMethod.INTERPOLATED, "ping_age_s": 60,
    }  # fmt: skip
    return AISPosition.model_validate(values | changes)


def test_moving_ships_are_expected_where_radar_draws_them(dataset: SyntheticDataset) -> None:
    for vessel in dataset.truth.vessels:
        if vessel.apparent_lat is None or vessel.apparent_lon is None:
            continue
        ship = ais(
            lat=vessel.lat, lon=vessel.lon, sog_knots=vessel.sog_knots, cog_deg=vessel.cog_deg
        )

        track = on_radar(dataset.scene, ship, MatchSettings())

        drawn = (vessel.apparent_lat, vessel.apparent_lon)
        assert geodesic_distance_m(track.apparent, drawn) < 1


def test_radius_grows_with_speed_and_lag_up_to_the_cap(dataset: SyntheticDataset) -> None:
    def radius(**changes: object) -> float:
        return on_radar(dataset.scene, ais(**changes), MatchSettings()).match_radius_m

    old = {"method": PositionMethod.EXTRAPOLATED, "ping_age_s": 600}
    assert radius() == 500
    assert 500 < radius(sog_knots=5) < radius(sog_knots=5, **old) < 1500
    assert radius(sog_knots=25, **old) == 1500
    assert radius(source_uncertainty_m=5000) == 1500
    late = on_radar(dataset.scene, ais(sog_knots=12, **old), MatchSettings())
    assert late.reach_m > 12 * 0.5 * 600 > late.match_radius_m


def test_missing_scene_heading_is_worked_out(dataset: SyntheticDataset) -> None:
    ship = ais(sog_knots=12, cog_deg=100)
    bare = dataset.scene.model_copy(
        update={"platform_heading_deg": None, "incidence_angle_deg": None}
    )

    known = on_radar(dataset.scene, ship, MatchSettings()).apparent
    guessed = on_radar(bare, ship, MatchSettings()).apparent

    assert geodesic_distance_m(known, (ship.lat, ship.lon)) > 300
    assert geodesic_distance_m(known, guessed) < 25


@pytest.mark.parametrize(
    ("orbit", "lat", "heading"),
    [
        (OrbitDirection.DESCENDING, 0, 192), (OrbitDirection.ASCENDING, 0, 348),
        (OrbitDirection.DESCENDING, 57, 197), (OrbitDirection.ASCENDING, -57, 343),
    ],
)  # fmt: skip
def test_sentinel1_heading(orbit: OrbitDirection, lat: float, heading: float) -> None:
    assert sentinel1_heading_deg(orbit, lat) == pytest.approx(heading, abs=1)


def test_distances_are_metres_on_the_ground(dataset: SyntheticDataset) -> None:
    a, b = (-1.8, -92.2), (-1.75, -92.15)

    [[distance]] = distances_m([a], [b], dataset.scene.crs)

    assert distance == pytest.approx(geodesic_distance_m(a, b), rel=1e-3)
    assert distances_m([], [b], dataset.scene.crs).shape == (0, 1)


def test_assignment_is_one_to_one_and_respects_the_radius() -> None:
    distances = np.array([[100.0, 120.0], [110.0, 400.0], [2000.0, 2000.0]])

    assert sorted(assign(distances, [500, 500])) == [(0, 1), (1, 0)]
    assert assign(np.array([[500.0]]), [500]) == [(0, 0)]
    assert assign(np.array([[500.1]]), [500]) == []
    assert assign(np.empty((0, 3)), [1, 1, 1]) == []


def test_a_good_pair_is_not_broken_up_to_explain_a_ghost() -> None:
    """Ship A's hull fits perfectly. B's hull was not seen, and a ghost lies near A.

    Making as many pairs as possible would give A to the ghost and B to A's hull.
    """
    #                      A      B
    distances = np.array([[10, 1400.0], [900, 2500.0]])

    assert assign(distances, [1000, 1500]) == [(0, 0)]


def test_assignment_is_the_cheapest_possible() -> None:
    rng = np.random.default_rng(0)
    for _ in range(50):
        distances = rng.uniform(0, 1500, (4, 4))
        chosen = assign(distances, [1000] * 4)

        def cost(pairs: list[tuple[int, int]]) -> float:
            return sum((distances[p] / 1000) ** 2 for p in pairs) + (8 - 2 * len(pairs)) / 2  # noqa: B023

        best = min(
            cost(list(zip(rows, cols, strict=True)))
            for size in range(5)
            for rows in itertools.combinations(range(4), size)
            for cols in itertools.permutations(range(4), size)
            if all(distances[p] <= 1000 for p in zip(rows, cols, strict=True))
        )
        assert cost(chosen) == pytest.approx(best)
