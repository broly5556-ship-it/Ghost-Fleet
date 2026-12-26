"""Oil platforms, wind turbines and other fixed objects at sea.

They are as bright as ships and send no ship AIS, so each one would be reported as a ghost in
every image. Two ways to know them: a file of known positions, or earlier images of the same
place, because a platform is always in exactly the same spot and a ship almost never is.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import geopandas as gpd
import numpy as np
from scipy.spatial import cKDTree

from src.contracts import LatLon, SARDetection
from src.geo import project, utm_crs


def structures_from_files(files: Iterable[Path]) -> list[LatLon]:
    """Read known positions from point or polygon files (GeoJSON, Shapefile, GeoPackage)."""
    places: list[LatLon] = []
    for file in files:
        frame = gpd.read_file(file)
        frame = frame.set_crs("EPSG:4326") if frame.crs is None else frame.to_crs("EPSG:4326")
        points = frame.geometry.representative_point()
        places += [(float(point.y), float(point.x)) for point in points]
    return places


def recurring_targets(
    images: Sequence[Sequence[SARDetection]], min_images: int = 3, within_m: float = 50.0
) -> list[LatLon]:
    """Find targets that sit in the same spot in at least ``min_images`` images.

    Use images days or weeks apart. In three images of Los Angeles taken over 24 days, platforms
    moved less than 45 m between images. A ship that stays anchored in one spot for the whole
    period is treated as fixed too.
    """
    if min_images < 2:
        raise ValueError("a target must be seen in at least two images to count as recurring")
    hulls = [(number, hull) for number, image in enumerate(images) for hull in image]
    if not hulls:
        return []
    crs = utm_crs(hulls[0][1].lat, hulls[0][1].lon)
    points = np.array([project(hull.lat, hull.lon, crs) for _, hull in hulls])
    tree = cKDTree(points)
    places: list[LatLon] = []
    counted: set[int] = set()
    for index, neighbours in enumerate(tree.query_ball_point(points, within_m)):
        if index not in counted and len({hulls[i][0] for i in neighbours}) >= min_images:
            places.append((hulls[index][1].lat, hulls[index][1].lon))
            counted.update(neighbours)
    return places
