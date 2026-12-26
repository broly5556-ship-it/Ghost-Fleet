"""Metric geometry. Nothing here does Euclidean maths on latitude/longitude degrees."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import numpy.typing as npt
from pyproj import Geod, Transformer

from src.contracts import BoundingBox, LatLon, OrbitDirection, SARScene

WGS84 = Geod(ellps="WGS84")
KNOT_MPS = 1852 / 3600

SENTINEL1_SLANT_RANGE_M = 850_000.0
"""Typical mid-swath slant range for Sentinel-1 IW."""
SENTINEL1_VELOCITY_MPS = 7_500.0
SENTINEL1_INCIDENCE_DEG = 39.0
"""Typical mid-swath incidence angle for Sentinel-1 IW, which spans 29 to 46 degrees."""
_SENTINEL1_INCLINATION_DEG = 98.18
_SENTINEL1_GROUND_SPEED_MPS = 6_770.0
_EARTH_SPIN_MPS = 465.1

FloatArray = npt.NDArray[np.float64]
Affine6 = tuple[float, float, float, float, float, float]


@lru_cache(maxsize=64)
def _transformer(source: str, target: str) -> Transformer:
    return Transformer.from_crs(source, target, always_xy=True)


def utm_crs(lat: float, lon: float) -> str:
    """EPSG code of the UTM zone holding a point, with the Norway and Svalbard exceptions."""
    if not -80 <= lat <= 84:
        raise ValueError(f"UTM is not defined at latitude {lat}")
    zone = min(int((lon + 180) // 6) + 1, 60)
    if 56 <= lat < 64 and 3 <= lon < 12:
        zone = 32
    elif lat >= 72 and 0 <= lon < 42:
        zone = 31 if lon < 9 else 33 if lon < 21 else 35 if lon < 33 else 37
    return f"EPSG:{(32600 if lat >= 0 else 32700) + zone}"


def project(lat: float, lon: float, crs: str) -> tuple[float, float]:
    """WGS84 to ``(x, y)`` in ``crs``."""
    x, y = _transformer("EPSG:4326", crs).transform(lon, lat, errcheck=True)
    return float(x), float(y)


def unproject(x: float, y: float, crs: str) -> LatLon:
    """``(x, y)`` in ``crs`` to WGS84 ``(lat, lon)``."""
    lon, lat = _transformer(crs, "EPSG:4326").transform(x, y, errcheck=True)
    return float(lat), float(lon)


def project_bounds(bbox: BoundingBox, crs: str) -> tuple[float, float, float, float]:
    """Smallest ``(min_x, min_y, max_x, max_y)`` in ``crs`` that covers the whole box."""
    bounds = _transformer("EPSG:4326", crs).transform_bounds(*bbox.as_tuple(), densify_pts=21)
    return tuple(float(value) for value in bounds)  # type: ignore[return-value]


def unproject_bounds(bounds: tuple[float, float, float, float], crs: str) -> BoundingBox:
    west, south, east, north = _transformer(crs, "EPSG:4326").transform_bounds(
        *bounds, densify_pts=21
    )
    return BoundingBox(west=west, south=south, east=east, north=north)


def pixel_to_latlon(scene: SARScene, row: float, col: float) -> LatLon:
    """Scene pixel coordinates to WGS84. See ``contracts`` for the pixel convention."""
    a, b, c, d, e, f = scene.transform
    return unproject(a * col + b * row + c, d * col + e * row + f, scene.crs)


def latlon_to_pixel(scene: SARScene, lat: float, lon: float) -> tuple[float, float]:
    """WGS84 to scene ``(row, col)``. The result may fall outside the raster."""
    a, b, c, d, e, f = scene.transform
    x, y = project(lat, lon, scene.crs)
    det = a * e - b * d
    col = (e * (x - c) - b * (y - f)) / det
    row = (a * (y - f) - d * (x - c)) / det
    return row, col


def destination(lat: float, lon: float, bearing_deg: float, distance_m: float) -> LatLon:
    """Point reached along a geodesic. A negative distance goes backwards."""
    end_lon, end_lat, _ = WGS84.fwd(lon, lat, bearing_deg, distance_m)
    return float(end_lat), float(end_lon)


def geodesic_distance_m(a: LatLon, b: LatLon) -> float:
    _, _, distance = WGS84.inv(a[1], a[0], b[1], b[0])
    return float(distance)


def pad_bbox(bbox: BoundingBox, margin_m: float) -> BoundingBox:
    """Grow a box by at least ``margin_m`` on every side."""
    if margin_m < 0:
        raise ValueError("margin must not be negative")
    if margin_m == 0:
        return bbox
    south, _ = destination(bbox.south, bbox.west, 180, margin_m)
    north, _ = destination(bbox.north, bbox.west, 0, margin_m)
    if south >= bbox.south or north <= bbox.north:
        raise ValueError("padded box would cross a pole")
    # A degree of longitude is shortest at the padded edge farthest from the equator.
    widest = max(abs(south), abs(north))
    lon_margin = destination(widest, 0, 90, margin_m)[1]
    return BoundingBox(
        west=bbox.west - lon_margin, south=south, east=bbox.east + lon_margin, north=north
    )


def sar_azimuth_shift_m(
    sog_knots: float,
    cog_deg: float,
    platform_heading_deg: float,
    incidence_angle_deg: float,
    slant_range_m: float = SENTINEL1_SLANT_RANGE_M,
    platform_velocity_mps: float = SENTINEL1_VELOCITY_MPS,
) -> float:
    """Displacement of a moving ship's radar image along the satellite's flight direction.

    ``shift = R / V * v_radial``, where ``v_radial`` is the ship's speed towards the radar.
    Assumes a right-looking radar, which Sentinel-1 is. A ship closing on the radar appears
    ahead of its true position (positive), and one moving away appears behind it (negative).
    """
    look_deg = platform_heading_deg + 90
    away_mps = sog_knots * KNOT_MPS * math.cos(math.radians(cog_deg - look_deg))
    towards_mps = -away_mps * math.sin(math.radians(incidence_angle_deg))
    return slant_range_m / platform_velocity_mps * towards_mps


def sentinel1_heading_deg(orbit: OrbitDirection, lat: float) -> float:
    """Direction Sentinel-1 flies over the ground at a latitude, for scenes that don't record it.

    Follows from the orbit's inclination and the Earth turning underneath.
    """
    cos_lat = math.cos(math.radians(lat))
    sin_track = math.cos(math.radians(_SENTINEL1_INCLINATION_DEG)) / cos_lat
    if abs(sin_track) >= 1:
        raise ValueError(f"Sentinel-1 does not fly over latitude {lat}")
    east = _SENTINEL1_GROUND_SPEED_MPS * sin_track - _EARTH_SPIN_MPS * cos_lat
    north = _SENTINEL1_GROUND_SPEED_MPS * math.sqrt(1 - sin_track**2)
    if orbit is OrbitDirection.DESCENDING:
        north = -north
    return math.degrees(math.atan2(east, north)) % 360
