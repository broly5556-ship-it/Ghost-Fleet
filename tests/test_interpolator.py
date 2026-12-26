from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd
import pytest

from src.contracts import AISPosition, PositionMethod
from src.geo import KNOT_MPS, destination, geodesic_distance_m
from src.ingestion.ais_client import normalize_ais
from src.matching.interpolator import positions_at

T_SAR = datetime(2026, 6, 1, 6, tzinfo=UTC)
START = (-1.8, -92.2)


def ping(
    minutes: float, at: tuple[float, float], sog: float | None = None, cog: float | None = None,
    **extra: Any,
) -> dict[str, Any]:  # fmt: skip
    return {
        "mmsi": "200000001", "timestamp_utc": T_SAR + timedelta(minutes=minutes),
        "lat": at[0], "lon": at[1], "sog_knots": sog, "cog_deg": cog, **extra,
    }  # fmt: skip


def table(*pings: dict[str, Any]) -> pd.DataFrame:
    return normalize_ais(pd.DataFrame(list(pings)), "test")


def only(*pings: dict[str, Any]) -> AISPosition:
    [position] = positions_at(table(*pings), T_SAR)
    return position


def sail(minutes: float, sog: float = 15, cog: float = 95) -> tuple[float, float]:
    return destination(*START, cog, sog * KNOT_MPS * minutes * 60)


@pytest.mark.parametrize("minutes", [-10, 10])
def test_ten_minutes_of_lag_is_carried_along_the_course(minutes: float) -> None:
    ship = only(ping(minutes, sail(minutes), 15, 95))

    assert ship.method is PositionMethod.EXTRAPOLATED
    assert ship.ping_age_s == 600
    # The raw position is 4.6 km away.
    assert geodesic_distance_m((ship.lat, ship.lon), START) < 1


def test_between_two_positions() -> None:
    ship = only(ping(-24, sail(-24), 15, 95), ping(-4, sail(-4), 15, 95), ping(5, sail(5), 15, 95))

    assert ship.method is PositionMethod.INTERPOLATED
    assert ship.ping_age_s == 240
    assert geodesic_distance_m((ship.lat, ship.lon), START) < 1


def test_a_turn_is_followed_instead_of_cut() -> None:
    """A quarter turn of 2 km radius takes 10 minutes at about 10 knots."""
    radius, speed = 2000.0, 2000.0 * 3.14159 / 2 / 600 / KNOT_MPS
    centre = START
    before, middle, after = (destination(*centre, bearing, radius) for bearing in (270, 315, 0))

    curved = only(ping(-5, before, speed, 0), ping(5, after, speed, 90))
    straight = only(ping(-5, before), ping(5, after))

    assert geodesic_distance_m((curved.lat, curved.lon), middle) < 40
    assert geodesic_distance_m((straight.lat, straight.lon), middle) > 500


def test_speed_and_course_are_worked_out_when_the_source_has_none() -> None:
    ship = only(ping(-30, sail(-30)), ping(30, sail(30)))

    assert ship.sog_knots == pytest.approx(15, abs=0.1)
    assert ship.cog_deg == pytest.approx(95, abs=0.5)


def test_without_course_the_last_position_is_kept() -> None:
    ship = only(ping(-10, START, 12))

    assert (ship.lat, ship.lon) == pytest.approx(START)


def test_silent_ships_are_left_out() -> None:
    assert positions_at(table(ping(-61, START, 0, 0), ping(61, START, 0, 0)), T_SAR) == []
    assert positions_at(table(), T_SAR) == []


def test_a_single_wild_position_is_ignored() -> None:
    ship = only(
        ping(-4, sail(-4), 15, 95),
        ping(-1, (10.0, 0.0), 15, 95),
        ping(3, sail(3), 15, 95),
    )

    assert geodesic_distance_m((ship.lat, ship.lon), START) < 1


def test_two_ships_sharing_a_number_are_not_averaged() -> None:
    elsewhere = destination(*START, 0, 300_000)

    ship = only(ping(-1, START, 0, 0), ping(5, elsewhere, 0, 0))

    assert ship.method is PositionMethod.EXTRAPOLATED
    assert geodesic_distance_m((ship.lat, ship.lon), START) < 1


def test_source_uncertainty_and_ship_details_are_carried_along() -> None:
    ship = only(
        ping(-10, START, 10, 0, position_uncertainty_m=1500, timestamp_uncertainty_s=1800,
             vessel_length_m=90, flag="PAN", vessel_type="CARGO")
    )  # fmt: skip

    assert ship.source_uncertainty_m == pytest.approx(1500 + 10 * KNOT_MPS * 1800)
    assert (ship.vessel_length_m, ship.flag, ship.vessel_type) == (90, "PAN", "CARGO")


def test_crossing_the_date_line() -> None:
    west, east = (0.0, 179.99), (0.0, -179.99)

    ship = only(ping(-5, west, 7.2, 90), ping(5, east, 7.2, 90))

    assert abs(ship.lon) == pytest.approx(180, abs=0.001)
