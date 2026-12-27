"""Named areas of interest, read from a YAML or JSON file."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError, field_validator

from src.contracts import BoundingBox, Contract

DEFAULT_AREAS_FILE = Path(__file__).resolve().parents[2] / "config" / "areas.yaml"


class AISSource(StrEnum):
    GFW = "gfw"
    NOAA = "noaa"
    DMA = "dma"
    SPIRE = "spire"


class Area(Contract):
    """Where to look, and the map data that belongs to it."""

    name: str
    description: str = ""
    bbox: BoundingBox
    ais: AISSource | None = None
    coastline: tuple[Path, ...] = ()
    mpa: tuple[Path, ...] = ()
    eez: tuple[Path, ...] = ()
    structures: tuple[Path, ...] = ()

    @field_validator("bbox", mode="before")
    @classmethod
    def _from_list(cls, value: Any) -> Any:
        if isinstance(value, list | tuple):
            if len(value) != 4:
                raise ValueError("bbox needs four numbers: west, south, east, north")
            return dict(zip(("west", "south", "east", "north"), value, strict=True))
        return value


def load_areas(path: Path = DEFAULT_AREAS_FILE) -> dict[str, Area]:
    """Read every area in a file. File paths inside it are relative to the file itself."""
    try:
        # JSON is a subset of YAML, so this reads both.
        entries = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"{path} is not valid YAML or JSON: {error}") from error
    if not isinstance(entries, dict):
        raise ValueError(f"{path} must map area names to their settings")
    areas = {}
    for name, entry in entries.items():
        try:
            area = Area.model_validate({"name": str(name), **(entry or {})})
        except (ValidationError, TypeError) as error:
            raise ValueError(f"area '{name}' in {path} is not valid: {error}") from error
        files = {
            field: tuple(path.parent / file for file in getattr(area, field))
            for field in ("coastline", "mpa", "eez", "structures")
        }
        areas[area.name] = area.model_copy(update=files)
    return areas
