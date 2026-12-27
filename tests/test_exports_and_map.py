"""The files and the map of the practice scene, checked against its answer key."""

from __future__ import annotations

import base64
import json
import re
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import from_bounds
from shapely.geometry import box

from src.contracts import AISPosition, MatchCategory
from src.geo import geodesic_distance_m, project
from src.ingestion.mock_provider import ReplayAISProvider, SyntheticDataset
from src.matching.classifier import GHOST_CATEGORIES
from src.matching.zones import Zone, ZoneKind, Zones
from src.pipeline.exporters import export, load_detections, save_detections, summary_table
from src.pipeline.runner import Analysis, Coastline, analyse, detect
from src.vision.cfar_detector import CfarDetector
from src.viz.map_builder import last_seen, radar_image, save_map

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def analysis(dataset: SyntheticDataset) -> Analysis:
    run = detect(dataset.scene, CfarDetector(), Coastline(files=(dataset.land_path,), buffer_m=150))
    ais = ReplayAISProvider(dataset.directory).fetch_for_scene(
        dataset.scene, lookback=timedelta(hours=11)
    )
    west, south, east, north = dataset.scene.bounds_wgs84.as_tuple()
    middle = (west + east) / 2
    zones = Zones(
        [
            Zone(ZoneKind.MPA, "Reserve <West>", box(west, south, middle, north)),
            Zone(ZoneKind.EEZ, "Economic zone", box(west - 9, south - 9, east + 9, north + 9)),
        ]
    )
    return analyse(dataset.scene, run, ais, zones)


# --- Files -----------------------------------------------------------------------------------


def test_all_files_agree_with_the_results(analysis: Analysis, tmp_path: Path) -> None:
    written = export(analysis, tmp_path)

    assert {path.name for path in written} == {path.name for path in tmp_path.iterdir()}
    layers = {path.stem: gpd.read_file(path) for path in tmp_path.glob("*.geojson")}
    funnel = analysis.funnel
    assert len(layers["detections"]) == funnel["raw"] == 14
    assert len(layers["matches"]) == funnel["matched"] == 7
    assert len(layers["ghosts"]) == funnel["ghosts"] == 4
    assert len(layers["ais_positions"]) == funnel["matched"] + funnel["ais_only"] == 8
    assert json.loads((tmp_path / "run.json").read_text("utf-8"))["funnel"] == funnel

    table = summary_table(analysis)
    csv = pd.read_csv(tmp_path / "ships.csv", dtype=table.dtypes.to_dict())
    pd.testing.assert_frame_equal(csv, table)
    pd.testing.assert_frame_equal(
        pd.read_parquet(tmp_path / "ships.parquet"), table, check_dtype=False
    )


def test_coordinates_are_longitude_first(analysis: Analysis, tmp_path: Path) -> None:
    export(analysis, tmp_path)
    west, south, east, north = analysis.scene.bounds_wgs84.as_tuple()

    ghosts = gpd.read_file(tmp_path / "ghosts.geojson")

    assert ghosts.crs == "EPSG:4326"
    assert ghosts.geometry.x.between(west, east).all()
    assert ghosts.geometry.y.between(south, north).all()
    assert list(ghosts["ghost_risk_score"]) == sorted(ghosts["ghost_risk_score"], reverse=True)


def test_match_vectors_join_the_ship_to_its_hull(analysis: Analysis, tmp_path: Path) -> None:
    export(analysis, tmp_path)

    for feature in json.loads((tmp_path / "matches.geojson").read_text("utf-8"))["features"]:
        row = feature["properties"]
        start, end = feature["geometry"]["coordinates"]
        ship = analysis.positions[row["mmsi"]]
        hull = analysis.hulls[row["detection_id"]]
        assert geodesic_distance_m((start[1], start[0]), (ship.lat, ship.lon)) < 1
        assert geodesic_distance_m((end[1], end[0]), (hull.lat, hull.lon)) < 1


def test_same_input_gives_the_same_files(analysis: Analysis, tmp_path: Path) -> None:
    first, second = export(analysis, tmp_path / "a"), export(analysis, tmp_path / "b")

    for a, b in zip(first, second, strict=True):
        assert a.read_bytes() == b.read_bytes(), a.name


def test_a_scene_without_any_ship(analysis: Analysis, tmp_path: Path) -> None:
    nothing = analysis.detection_run.model_copy(update={"ships": (), "coastal": ()})
    empty = analyse(analysis.scene, nothing, analysis.ais.iloc[:0])

    export(empty, tmp_path)
    page = save_map(empty, tmp_path / "map.html").read_text("utf-8")

    assert json.loads((tmp_path / "ghosts.geojson").read_text("utf-8"))["features"] == []
    assert len(pd.read_csv(tmp_path / "ships.csv")) == 0
    assert "No suspects in this image" in page


def test_detections_can_be_stored_and_read_back(analysis: Analysis, tmp_path: Path) -> None:
    save_detections(analysis.detection_run, tmp_path)

    assert load_detections(tmp_path) == analysis.detection_run
    with pytest.raises(FileNotFoundError, match="detect"):
        load_detections(tmp_path / "elsewhere")


def test_database_import_has_the_columns_of_the_table(analysis: Analysis) -> None:
    schema = (ROOT / "sql" / "schema.sql").read_text("utf-8")
    view = schema.split("CREATE VIEW verdict_import AS\nSELECT")[1].split("FROM verdict")[0]

    columns = [part.split()[-1] for part in re.sub(r"\s+", " ", view).split(",")]

    assert columns == list(summary_table(analysis).columns)
    for category in MatchCategory:
        assert f"'{category}'" in schema


# --- Map -------------------------------------------------------------------------------------


def test_radar_picture_lines_up_with_the_markers(analysis: Analysis) -> None:
    """Every ship must be bright in the picture where the map puts its marker."""
    picture, (west, south, east, north) = radar_image(analysis.scene.raster_path, 2400)
    height, width = picture.shape[1:]
    corners = [project(south, west, "EPSG:3857"), project(north, east, "EPSG:3857")]
    to_pixel = ~from_bounds(*corners[0], *corners[1], width, height)
    typical = np.median(picture[0])

    for hull in analysis.detection_run.ships:
        col, row = to_pixel @ project(hull.lat, hull.lon, "EPSG:3857")
        around = picture[0, int(row) - 1 : int(row) + 2, int(col) - 1 : int(col) + 2]
        assert around.max() > typical + 60, hull.detection_id


def test_large_images_are_shrunk_and_empty_borders_are_transparent(
    paint_scene: Callable[..., Any],
) -> None:
    scene = paint_scene([], nodata_columns=400)

    picture, _ = radar_image(scene.raster_path, 300)

    assert max(picture.shape) == 300
    assert (picture[1, 150, :80] == 0).all()
    assert (picture[1, 150, 120:290] == 255).all()


def test_map_works_without_a_web_server(analysis: Analysis, tmp_path: Path) -> None:
    page = save_map(analysis, tmp_path / "map.html").read_text("utf-8")

    assert re.findall(r'<(?:script|link)[^>]+(?:src|href)="(?!data:)', page) == []
    assert "Invented practice data" in page
    assert page.count('class=\\"gf-ghost') == page.count("data-suspect=") == 4
    assert "Suspected ghosts (4)" in page
    assert "Matched with AIS (7)" in page
    pictures = re.findall(r"data:image/png;base64,([A-Za-z0-9+/=]+)", page)
    assert len(pictures) == 5  # the scene, and a close-up of each suspect
    largest = base64.b64decode(max(pictures, key=len))
    with MemoryFile(largest) as memory, memory.open() as image:
        assert image.count == 2  # grey and transparency


def test_text_from_ais_cannot_run_in_the_page(analysis: Analysis, tmp_path: Path) -> None:
    """Nor on this computer: Folium evaluates popups as templates."""
    nasty = "</script><img src=x onerror=alert(1)>`${alert(2)}`{{ 7*7 }}\\"
    positions: dict[str, AISPosition] = {
        mmsi: ship.model_copy(update={"vessel_type": nasty})
        for mmsi, ship in analysis.positions.items()
    }
    attacked = Analysis(
        analysis.scene, analysis.detection_run, analysis.ais, positions,
        analysis.results, analysis.land, analysis.zones,
    )  # fmt: skip

    page = save_map(attacked, tmp_path / "map.html").read_text("utf-8")

    assert "onerror=alert(1)&gt;&#96;&#36;&#123;alert(2)&#125;&#96;&#123;&#123; 7*7" in page
    assert "<img src=x" not in page
    assert "Reserve <West>" not in page
    assert "Reserve &lt;West&gt;" in page


def test_dark_ships_are_drawn_from_their_last_position(analysis: Analysis) -> None:
    [dark] = [r for r in analysis.results if r.category is MatchCategory.DARK_EVENT_CORROBORATED]
    assert dark.dark_event_mmsi is not None
    ais = analysis.ais[analysis.ais["mmsi"] == dark.dark_event_mmsi]
    newest = ais.sort_values("timestamp_utc").iloc[-1]

    assert last_seen(analysis, dark.dark_event_mmsi) == (newest["lat"], newest["lon"])


def test_zones_reach_the_verdicts(analysis: Analysis) -> None:
    ghosts = [r for r in analysis.results if r.category in GHOST_CATEGORIES]

    assert all("EEZ: Economic zone" in ghost.zones for ghost in ghosts)
    assert {"MPA: Reserve <West>" in ghost.zones for ghost in ghosts} == {True, False}


def test_raster_is_only_read(analysis: Analysis, tmp_path: Path) -> None:
    before = analysis.scene.raster_path.read_bytes()
    save_map(analysis, tmp_path / "map.html")
    assert analysis.scene.raster_path.read_bytes() == before
    with rasterio.open(analysis.scene.raster_path) as raster:
        assert raster.count == 2
