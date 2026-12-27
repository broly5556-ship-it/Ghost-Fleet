"""Marine protected areas and exclusive economic zones."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import geopandas as gpd
import shapely
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry

from src.contracts import BoundingBox

_NAME_COLUMNS = ("name", "geoname", "site_name", "name_eng", "orig_name", "wdpa_name")


class ZoneKind(StrEnum):
    MPA = "MPA"
    EEZ = "EEZ"


@dataclass(frozen=True)
class Zone:
    """An area on the map, in WGS84."""

    kind: ZoneKind
    name: str
    area: BaseGeometry


class Zones:
    """Answers which zones a place is in."""

    def __init__(self, zones: Iterable[Zone] = ()) -> None:
        self._zones = tuple(zones)
        self._tree = shapely.STRtree([zone.area for zone in self._zones])

    @classmethod
    def from_files(
        cls, files: Mapping[ZoneKind, Sequence[Path]], near: BoundingBox | None = None
    ) -> Zones:
        """Read polygon files (GeoJSON, Shapefile, GeoPackage), optionally only around ``near``."""
        window = near and gpd.GeoSeries([shapely.box(*near.as_tuple())], crs="EPSG:4326")
        zones = []
        for kind, paths in files.items():
            for path in paths:
                frame = gpd.read_file(path, bbox=window)
                frame = (
                    frame.set_crs("EPSG:4326") if frame.crs is None else frame.to_crs("EPSG:4326")
                )
                columns = {str(column).lower(): column for column in frame.columns}
                named = next((columns[name] for name in _NAME_COLUMNS if name in columns), None)
                names = frame[named].fillna(path.stem) if named else [path.stem] * len(frame)
                areas = shapely.make_valid(frame.geometry.to_numpy())
                zones += [
                    Zone(kind, str(name), area) for name, area in zip(names, areas, strict=True)
                ]
        return cls(zones)

    def __iter__(self) -> Iterator[Zone]:
        return iter(self._zones)

    def at(self, lat: float, lon: float) -> list[Zone]:
        found = self._tree.query(Point(lon, lat), predicate="intersects")
        return [self._zones[index] for index in sorted(found)]
