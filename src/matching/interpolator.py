"""Where was each AIS ship at the instant of the radar pass?

AIS positions almost never fall on the exact second. A ship at 12 knots moves 370 m a minute, so
comparing raw positions would pair hulls with the wrong ships.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from src.contracts import AISPosition, LatLon, PositionMethod
from src.geo import KNOT_MPS, WGS84, destination, geodesic_distance_m
from src.logging_setup import log_event

logger = logging.getLogger(__name__)

DEFAULT_MAX_GAP = timedelta(minutes=60)
_IMPOSSIBLE_KNOTS = 60.0
_MIN_BASELINE_S = 60.0
"""Shortest time between two positions from which to work out a speed."""


@dataclass(frozen=True)
class _Ping:
    seconds: float
    """Relative to ``t_SAR``. Negative is before."""
    at: LatLon
    sog: float | None
    cog: float | None
    uncertainty_m: float
    time_uncertainty_s: float

    @property
    def velocity(self) -> npt.NDArray[np.float64] | None:
        """``(east, north)`` in m/s, or None if speed or course is missing."""
        if self.sog is None or self.cog is None:
            return None
        angle = math.radians(self.cog)
        speed = self.sog * KNOT_MPS
        return np.array([speed * math.sin(angle), speed * math.cos(angle)])


def positions_at(
    ais: pd.DataFrame, moment: datetime, max_gap: timedelta = DEFAULT_MAX_GAP
) -> list[AISPosition]:
    """Estimate every ship's position at ``moment``, ordered by MMSI.

    Ships not heard within ``max_gap`` of ``moment`` are left out: their position is a guess.
    """
    seconds = (ais["timestamp_utc"] - pd.Timestamp(moment)).dt.total_seconds()
    near = ais[seconds.abs() <= max_gap.total_seconds()].assign(seconds=seconds)
    positions = [
        _position(str(mmsi), track.sort_values("seconds"))
        for mmsi, track in near.groupby("mmsi", sort=True)
    ]
    log_event(
        logger,
        logging.INFO,
        "ais_positions_estimated",
        vessels=int(ais["mmsi"].nunique()),
        estimated=len(positions),
        interpolated=sum(p.method is PositionMethod.INTERPOLATED for p in positions),
    )
    return positions


def _position(mmsi: str, track: pd.DataFrame) -> AISPosition:
    pings = _without_jumps([_ping(row) for row in track.to_dict("records")])
    before = next((ping for ping in reversed(pings) if ping.seconds <= 0), None)
    after = next((ping for ping in pings if ping.seconds >= 0), None)
    nearest = min((p for p in (before, after) if p), key=lambda ping: abs(ping.seconds))

    sog, cog = nearest.sog, nearest.cog
    if before and after and after.seconds > before.seconds and _knots(before, after) is not None:
        method = PositionMethod.INTERPOLATED
        at = _between(before, after)
        if (sog is None or cog is None) and after.seconds - before.seconds >= _MIN_BASELINE_S:
            sog = _knots(before, after)
            cog = _bearing(before.at, at) if at != before.at else _bearing(before.at, after.at)
    else:
        method = PositionMethod.EXTRAPOLATED
        moved = 0.0 if sog is None or cog is None else -nearest.seconds * sog * KNOT_MPS
        at = destination(*nearest.at, cog or 0.0, moved)

    speed_mps = (sog or 0.0) * KNOT_MPS
    details = track.iloc[-1]
    return AISPosition(
        mmsi=mmsi,
        lat=at[0],
        lon=at[1],
        sog_knots=sog,
        cog_deg=cog,
        method=method,
        ping_age_s=abs(nearest.seconds),
        source_uncertainty_m=nearest.uncertainty_m + speed_mps * nearest.time_uncertainty_s,
        vessel_length_m=_number(details["vessel_length_m"]),
        flag=_text(details["flag"]),
        vessel_type=_text(details["vessel_type"]),
    )


def _between(before: _Ping, after: _Ping) -> LatLon:
    """Follow a smooth curve that leaves and arrives at the reported speeds and courses.

    A straight line cuts the corner when a ship turns. On real AIS the curve halves the error of
    moving ships. Without speed and course it falls back to the straight (geodesic) line.
    """
    duration = after.seconds - before.seconds
    w = -before.seconds / duration
    bearing, _, distance = WGS84.inv(before.at[1], before.at[0], after.at[1], after.at[0])
    angle = math.radians(bearing)
    line = distance * np.array([math.sin(angle), math.cos(angle)])
    offset = w * line
    if before.velocity is not None and after.velocity is not None:
        offset = (
            (w**3 - 2 * w**2 + w) * duration * before.velocity
            + (3 * w**2 - 2 * w**3) * line
            + (w**3 - w**2) * duration * after.velocity
        )
    east, north = float(offset[0]), float(offset[1])
    return destination(*before.at, math.degrees(math.atan2(east, north)), math.hypot(east, north))


def _without_jumps(pings: list[_Ping]) -> list[_Ping]:
    """Drop single positions that a ship could not have reached and come back from."""
    kept = [
        ping
        for index, ping in enumerate(pings)
        if not (
            0 < index < len(pings) - 1
            and _knots(pings[index - 1], ping) is None
            and _knots(ping, pings[index + 1]) is None
            and _knots(pings[index - 1], pings[index + 1]) is not None
        )
    ]
    return kept


def _knots(a: _Ping, b: _Ping) -> float | None:
    """Speed needed to get from one position to the next, or None if no ship is that fast.

    Two positions that cannot belong to one ship usually mean two ships share an MMSI.
    """
    distance = max(geodesic_distance_m(a.at, b.at) - a.uncertainty_m - b.uncertainty_m, 0)
    knots = distance / max(b.seconds - a.seconds, 1.0) / KNOT_MPS
    # GPS noise looks like a high speed when two positions are only seconds apart.
    return None if knots > _IMPOSSIBLE_KNOTS and distance > 500 else knots


def _bearing(a: LatLon, b: LatLon) -> float:
    return float(WGS84.inv(a[1], a[0], b[1], b[0])[0]) % 360


def _ping(row: dict[Any, Any]) -> _Ping:
    return _Ping(
        seconds=float(row["seconds"]),
        at=(float(row["lat"]), float(row["lon"])),
        sog=_number(row["sog_knots"]),
        cog=_number(row["cog_deg"]),
        uncertainty_m=float(row["position_uncertainty_m"]),
        time_uncertainty_s=float(row["timestamp_uncertainty_s"]),
    )


def _number(value: Any) -> float | None:
    return None if pd.isna(value) else float(value)


def _text(value: Any) -> str | None:
    return None if pd.isna(value) else str(value)
