"""Pairing radar hulls with AIS ships, one to one."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.optimize import linear_sum_assignment

from src.contracts import AISPosition, Contract, LatLon, PositionMethod, SARDetection, SARScene
from src.geo import (
    KNOT_MPS,
    SENTINEL1_INCIDENCE_DEG,
    destination,
    project,
    sar_azimuth_shift_m,
    sentinel1_heading_deg,
)

FloatArray = npt.NDArray[np.float64]

_UNKNOWN_SPEED_KNOTS = 10.0
_SHIFT_ERROR = 0.3
"""The shift changes by up to this share across the swath, and with speed and course errors."""
_FORBIDDEN = 1e6


class MatchSettings(Contract):
    """How far from its expected place a hull may be and still count as the AIS ship.

    The drift shares are how far off a ship ends up, per metre travelled since its nearest AIS
    position. Checked against a day of real US AIS, for moving ships: with AIS positions 10
    minutes before and after, 93% end up inside the match radius, and 78% with only the one
    before. At 30 minutes the cap brings that down to 64% and 47%. The reach holds at least 93%
    in all these cases.
    """

    base_radius_m: float = 500.0
    max_radius_m: float = 1500.0
    drift_interpolated: float = 0.1
    drift_extrapolated: float = 0.3
    reach_interpolated: float = 0.35
    reach_extrapolated: float = 1.0


@dataclass(frozen=True)
class RadarTrack:
    """An AIS ship, placed where radar would draw it."""

    ais: AISPosition
    apparent: LatLon
    match_radius_m: float
    reach_m: float
    """How far off the ship could be if it turned or changed speed. Never below the radius."""


def on_radar(scene: SARScene, ais: AISPosition, settings: MatchSettings) -> RadarTrack:
    """Predict where a ship shows up on radar, and how sure that is.

    A moving ship is drawn away from its true position, along the satellite's track, by up to
    several hundred metres. Knowing its speed and course, that can be undone.
    """
    shift = 0.0
    apparent = (ais.lat, ais.lon)
    if ais.sog_knots and ais.cog_deg is not None:
        heading = scene.platform_heading_deg
        if heading is None:
            heading = sentinel1_heading_deg(scene.orbit_direction, ais.lat)
        incidence = scene.incidence_angle_deg or SENTINEL1_INCIDENCE_DEG
        shift = sar_azimuth_shift_m(ais.sog_knots, ais.cog_deg, heading, incidence)
        apparent = destination(ais.lat, ais.lon, heading, shift)

    speed = _UNKNOWN_SPEED_KNOTS if ais.sog_knots is None else ais.sog_knots
    travelled = speed * KNOT_MPS * ais.ping_age_s
    interpolated = ais.method is PositionMethod.INTERPOLATED
    fixed = settings.base_radius_m + _SHIFT_ERROR * abs(shift) + ais.source_uncertainty_m
    drift = settings.drift_interpolated if interpolated else settings.drift_extrapolated
    reach = settings.reach_interpolated if interpolated else settings.reach_extrapolated
    radius = min(fixed + drift * travelled, settings.max_radius_m)
    return RadarTrack(ais, apparent, radius, max(fixed + reach * travelled, radius))


def distances_m(hulls: Sequence[LatLon], others: Sequence[LatLon], crs: str) -> FloatArray:
    """Distance from every hull (rows) to every other point (columns), in a metric CRS."""
    a = np.array([project(lat, lon, crs) for lat, lon in hulls]).reshape(-1, 1, 2)
    b = np.array([project(lat, lon, crs) for lat, lon in others]).reshape(1, -1, 2)
    return np.asarray(np.hypot(*np.moveaxis(a - b, 2, 0)), np.float64)


def assign(distances: FloatArray, radii: Sequence[float]) -> list[tuple[int, int]]:
    """Pair rows with columns one to one, minimising the total cost (Hungarian algorithm).

    A pair costs ``(distance / radius)²`` and is impossible beyond the radius. Leaving a row or a
    column unpaired costs one half, so a lone pair inside its radius is always made. Two poor
    pairs are not made at the expense of one good one: that would hide a ghost next to a ship
    whose own hull fits its AIS position.
    """
    rows, cols = distances.shape
    if not rows or not cols:
        return []
    ratio = distances / np.asarray(radii, np.float64)
    cost = np.zeros((rows + cols, rows + cols))
    cost[:rows, :cols] = np.where(ratio <= 1, ratio**2, _FORBIDDEN)
    # A hair above one half, so that a pair exactly at its radius still wins.
    alone = 0.5 + 1e-9
    cost[:rows, cols:] = np.where(np.eye(rows, dtype=bool), alone, _FORBIDDEN)
    cost[rows:, :cols] = np.where(np.eye(cols, dtype=bool), alone, _FORBIDDEN)
    chosen_rows, chosen_cols = linear_sum_assignment(cost)
    return [
        (int(row), int(col))
        for row, col in zip(chosen_rows, chosen_cols, strict=True)
        if row < rows and col < cols and ratio[row, col] <= 1
    ]


def match(
    scene: SARScene,
    hulls: Sequence[SARDetection],
    tracks: Sequence[RadarTrack],
    reach: bool = False,
) -> dict[int, tuple[int, float]]:
    """Map each paired hull's index to its track's index and their distance in metres.

    With ``reach``, use the wider distance a ship could plausibly have moved.
    """
    distances = distances_m(
        [(h.lat, h.lon) for h in hulls], [t.apparent for t in tracks], scene.crs
    )
    radii = [track.reach_m if reach else track.match_radius_m for track in tracks]
    return {row: (col, float(distances[row, col])) for row, col in assign(distances, radii)}
