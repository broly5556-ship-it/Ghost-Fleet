"""Coastlines: which pixels are land, and which detections are too close to it."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import geopandas as gpd
import numpy as np
import shapely
from rasterio.features import rasterize
from rasterio.transform import Affine
from shapely.geometry import Point, box
from shapely.geometry.base import BaseGeometry

from src.contracts import SARScene
from src.geo import pad_bbox
from src.ingestion.errors import DataUnavailableError
from src.ingestion.http import HttpClient
from src.logging_setup import log_event
from src.vision.preprocess import Mask

logger = logging.getLogger(__name__)

DEFAULT_BUFFER_M = 150.0
SEARCH_RADIUS_M = 100_000.0
"""How far around a scene coastline is loaded, so distance to shore is right near the edges."""

_NATURAL_EARTH = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson"
_NATURAL_EARTH_FILES = ("ne_10m_land.geojson", "ne_10m_minor_islands.geojson")


class LandMask:
    """Land around one scene, in the scene's metric CRS."""

    def __init__(self, land: BaseGeometry, crs: str, buffer_m: float = DEFAULT_BUFFER_M) -> None:
        if buffer_m < 0:
            raise ValueError("buffer must not be negative")
        self.crs = crs
        self.buffer_m = buffer_m
        self._land = land
        self._parts = [part for part in getattr(land, "geoms", [land]) if not part.is_empty]
        self._tree = shapely.STRtree(self._parts)

    @classmethod
    def for_scene(
        cls, scene: SARScene, files: Sequence[Path], buffer_m: float = DEFAULT_BUFFER_M
    ) -> LandMask:
        """Load the land near ``scene`` from polygon files (GeoJSON, Shapefile, GeoPackage).

        No polygons near the scene means open ocean, so make sure the files cover the area.
        """
        if not files:
            raise ValueError("at least one coastline file is needed")
        area = pad_bbox(scene.bounds_wgs84, SEARCH_RADIUS_M).as_tuple()
        # With a CRS attached, so that files in other projections are searched correctly.
        window = gpd.GeoSeries([box(*area)], crs="EPSG:4326")
        parts: list[BaseGeometry] = []
        for file in files:
            frame = gpd.read_file(file, bbox=window)
            if frame.empty:
                continue
            frame = frame.set_crs("EPSG:4326") if frame.crs is None else frame.to_crs("EPSG:4326")
            nearby = shapely.make_valid(frame.geometry.to_numpy())
            clipped = gpd.GeoSeries(nearby, crs="EPSG:4326").clip(area)
            parts.extend(clipped.to_crs(scene.crs))
        land = shapely.union_all(parts)
        log_event(
            logger,
            logging.INFO,
            "land_loaded",
            files=[file.name for file in files],
            polygons=len(parts),
            buffer_m=buffer_m,
        )
        return cls(land, scene.crs, buffer_m)

    @property
    def geometry(self) -> BaseGeometry:
        """The land itself, without the buffer, in ``crs``."""
        return self._land

    def pixels(self, transform: Affine, shape: tuple[int, int]) -> Mask:
        """True where a pixel centre is on land. The coastal buffer is not included."""
        height, width = shape
        left, top = transform @ (0, 0)
        right, bottom = transform @ (width, height)
        window = box(min(left, right), min(top, bottom), max(left, right), max(top, bottom))
        near = [self._parts[index] for index in self._tree.query(window, predicate="intersects")]
        if not near:
            return np.zeros(shape, np.bool_)
        burned = rasterize(near, out_shape=shape, transform=transform, dtype="uint8")
        return np.asarray(burned, np.bool_)

    def distance_m(self, x: float, y: float) -> float | None:
        """Distance from a point to land, 0 on land, or None if there is none within reach."""
        if not self._parts:
            return None
        return float(self._land.distance(Point(x, y)))

    def excludes(self, x: float, y: float, outline: BaseGeometry) -> bool:
        """True if a target is coastal: its centre is in the buffer or its outline touches land."""
        distance = self.distance_m(x, y)
        if distance is None:
            return False
        return distance <= self.buffer_m or bool(self._tree.query(outline, "intersects").size)


def natural_earth_files(directory: Path, http: HttpClient | None = None) -> list[Path]:
    """Download the public-domain Natural Earth 1:10m land and islands once, and return them.

    Good enough to try things out anywhere. The line can be off by a kilometre or more, which a
    150 m buffer cannot absorb, so use OpenStreetMap land polygons for real coastal work:
    https://osmdata.openstreetmap.de/data/land-polygons.html (split, WGS84).
    """
    http = http or HttpClient()
    paths = [directory / name for name in _NATURAL_EARTH_FILES]
    for path in paths:
        if not path.is_file():
            http.download(f"{_NATURAL_EARTH}/{path.name}", path)
        if path.stat().st_size == 0:
            raise DataUnavailableError(f"{path} is empty. Delete it and try again.")
    return paths
