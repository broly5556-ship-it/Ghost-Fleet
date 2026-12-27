from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.contracts import BoundingBox
from src.ingestion.open_ais import DanishAISProvider, NoaaAISProvider
from src.pipeline.areas import AISSource, load_areas
from src.pipeline.runner import load_zones


def test_every_preset_can_be_used() -> None:
    areas = load_areas()

    assert {"galapagos", "south-atlantic-squid"} <= set(areas)
    for area in areas.values():
        assert area.description
        for file in (*area.mpa, *area.eez, *area.structures, *area.coastline):
            assert file.is_file()
        archive = {AISSource.NOAA: NoaaAISProvider, AISSource.DMA: DanishAISProvider}
        if area.ais in archive:
            assert any(box.contains(area.bbox) for box in archive[area.ais].COVERAGE), area.name


def test_galapagos_reserve_is_where_it_should_be() -> None:
    area = load_areas()["galapagos"]
    world = BoundingBox(west=-179, south=-80, east=179, north=80)

    zones = load_zones(area.mpa, (), world)

    [reserve] = zones.at(-0.8, -91.0)
    assert "Galapagos" in reserve.name
    assert "approximate" in reserve.name
    assert zones.at(-4.0, -91.0) == []


@pytest.mark.parametrize("suffix", ["yaml", "json"])
def test_own_areas_with_files_next_to_them(tmp_path: Path, suffix: str) -> None:
    path = tmp_path / f"mine.{suffix}"
    entry = {"bbox": [11, 56, 12, 57], "ais": "dma", "mpa": ["zones/park.geojson"]}
    path.write_text(json.dumps({"home": entry}), encoding="utf-8")

    area = load_areas(path)["home"]

    assert area.bbox == BoundingBox(west=11, south=56, east=12, north=57)
    assert area.ais is AISSource.DMA
    assert area.mpa == (tmp_path / "zones" / "park.geojson",)


@pytest.mark.parametrize(
    "content",
    [
        "home: {bbox: [11, 56, 12]}",
        "home: {bbox: [12, 56, 11, 57]}",
        "home: {bbox: [11, 56, 12, 57], colour: red}",
        "home: {bbox: [11, 56, 12, 57], ais: radio}",
        "home:",
        "- just\n- a list",
        "home: [unclosed",
    ],
)
def test_mistakes_in_the_file_are_explained(tmp_path: Path, content: str) -> None:
    path = tmp_path / "mine.yaml"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match=r"mine\.yaml"):
        load_areas(path)
