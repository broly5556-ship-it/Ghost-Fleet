"""Writes an analysis to GeoJSON, CSV, Parquet and JSON.

Every file is built from one table with a row per verdict, so they always agree.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from src.contracts import GHOST_CATEGORIES, MatchCategory
from src.pipeline.runner import Analysis, DetectionRun

DETECTIONS_FILE = "detections.json"
_COLUMNS: dict[str, str] = {
    "scene_id": "string",
    "acquired_at": "string",
    "category": "string",
    "reason": "string",
    "ghost_risk_score": "Float64",
    "detection_id": "string",
    "detector": "string",
    "confidence": "Float64",
    "lat": "Float64",
    "lon": "Float64",
    "length_m": "Float64",
    "width_m": "Float64",
    "distance_to_shore_m": "Float64",
    "mmsi": "string",
    "flag": "string",
    "vessel_type": "string",
    "vessel_length_m": "Float64",
    "ais_lat": "Float64",
    "ais_lon": "Float64",
    "sog_knots": "Float64",
    "cog_deg": "Float64",
    "ais_age_s": "Float64",
    "distance_m": "Float64",
    "match_radius_m": "Float64",
    "dark_event_mmsi": "string",
    "ais_gap_minutes": "Float64",
    "zones": "string",
    "risk_factors": "string",
}
"""Columns of the summary table. ``sql/schema.sql`` has the same ones in the same order."""
_DECIMALS = {"lat": 6, "lon": 6, "ais_lat": 6, "ais_lon": 6, "confidence": 3}
_TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def summary_table(analysis: Analysis) -> pd.DataFrame:
    """One row per verdict, in the order of the results: ghosts first, highest risk on top.

    ``lat`` and ``lon`` are where radar shows the hull. ``ais_lat`` and ``ais_lon`` are where the
    AIS ship was at that moment.
    """
    hulls = analysis.hulls
    rows = []
    for result in analysis.results:
        row: dict[str, Any] = {
            "scene_id": result.scene_id,
            "acquired_at": analysis.scene.t_sar.strftime(_TIME_FORMAT),
            "category": result.category.value,
            "reason": result.reason and result.reason.value,
            "ghost_risk_score": result.ghost_risk_score,
            "detection_id": result.detection_id,
            "mmsi": result.mmsi,
            "ais_lat": result.ais_lat_at_t_sar,
            "ais_lon": result.ais_lon_at_t_sar,
            "distance_m": result.distance_m,
            "match_radius_m": result.match_radius_m,
            "dark_event_mmsi": result.dark_event_mmsi,
            "ais_gap_minutes": result.ais_gap_minutes,
            "zones": "; ".join(result.zones) or None,
            "risk_factors": json.dumps(result.risk_factors) if result.risk_factors else None,
        }
        if result.detection_id is not None:
            hull = hulls[result.detection_id]
            row |= {
                "detector": hull.detector.value,
                "confidence": hull.confidence,
                "lat": hull.lat,
                "lon": hull.lon,
                "length_m": hull.length_m,
                "width_m": hull.width_m,
                "distance_to_shore_m": hull.distance_to_shore_m,
            }
        if result.mmsi is not None:
            ship = analysis.positions[result.mmsi]
            row |= {
                "flag": ship.flag,
                "vessel_type": ship.vessel_type,
                "vessel_length_m": ship.vessel_length_m,
                "sog_knots": ship.sog_knots,
                "cog_deg": ship.cog_deg,
                "ais_age_s": ship.ping_age_s,
            }
        rows.append(row)
    table = pd.DataFrame(rows, columns=list(_COLUMNS)).astype(_COLUMNS)
    numbers = [name for name, kind in _COLUMNS.items() if kind == "Float64"]
    return table.round({name: _DECIMALS.get(name, 1) for name in numbers})


Record = dict[str, Any]


def records(table: pd.DataFrame) -> list[Record]:
    """Rows without their empty cells, ready for JSON."""
    found = []
    for row in table.to_dict("records"):
        record = {str(name): value for name, value in row.items() if not pd.isna(value)}
        if "risk_factors" in record:
            record["risk_factors"] = json.loads(record["risk_factors"])
        found.append(record)
    return found


def _hull_point(row: Record) -> dict[str, Any]:
    return {"type": "Point", "coordinates": [row["lon"], row["lat"]]}


def _ais_point(row: Record) -> dict[str, Any]:
    return {"type": "Point", "coordinates": [row["ais_lon"], row["ais_lat"]]}


def _vector(row: Record) -> dict[str, Any]:
    return {
        "type": "LineString",
        "coordinates": [[row["ais_lon"], row["ais_lat"]], [row["lon"], row["lat"]]],
    }


def geojson_layers(table: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """The four GeoJSON layers by file name. Coordinates are WGS84 longitude, latitude."""
    rows = records(table)
    ghosts = {category.value for category in GHOST_CATEGORIES}

    def layer(
        wanted: Callable[[Record], bool], geometry: Callable[[Record], dict[str, Any]]
    ) -> dict[str, Any]:
        features = [
            {"type": "Feature", "properties": row, "geometry": geometry(row)}
            for row in rows
            if wanted(row)
        ]
        return {"type": "FeatureCollection", "features": features}

    return {
        "detections.geojson": layer(lambda row: "detection_id" in row, _hull_point),
        "ais_positions.geojson": layer(lambda row: "mmsi" in row, _ais_point),
        "matches.geojson": layer(
            lambda row: row["category"] == MatchCategory.MATCHED_LEGAL.value, _vector
        ),
        "ghosts.geojson": layer(lambda row: row["category"] in ghosts, _hull_point),
    }


def export(analysis: Analysis, directory: Path) -> list[Path]:
    """Write every file of one analysis and return their paths."""
    directory.mkdir(parents=True, exist_ok=True)
    table = summary_table(analysis)
    written = []
    for name, layer in geojson_layers(table).items():
        written.append(_write_json(directory / name, layer))

    csv, parquet = directory / "ships.csv", directory / "ships.parquet"
    table.to_csv(csv, index=False, lineterminator="\n")
    table.to_parquet(parquet, index=False)
    run = {
        "scene": analysis.scene.model_dump(mode="json", exclude={"raster_path"}),
        "raster": analysis.scene.raster_path.name,
        "ais_sources": sorted(analysis.ais["source"].dropna().unique()),
        "ais_positions": len(analysis.ais),
        "detector": analysis.detection_run.detector.value,
        "coastline": [file.name for file in analysis.detection_run.coastline.files],
        "coast_buffer_m": analysis.detection_run.coastline.buffer_m,
        "zones": [f"{zone.kind}: {zone.name}" for zone in analysis.zones],
        "funnel": analysis.funnel,
    }
    return [*written, csv, parquet, _write_json(directory / "run.json", run)]


def _write_json(path: Path, content: dict[str, Any]) -> Path:
    text = json.dumps(content, indent=1, ensure_ascii=False, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
    return path


def save_detections(run: DetectionRun, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    # Absolute, so that `match` also works when it is started from another folder.
    files = tuple(file.resolve() for file in run.coastline.files)
    portable = run.model_copy(
        update={"coastline": run.coastline.model_copy(update={"files": files})}
    )
    path = directory / DETECTIONS_FILE
    path.write_text(portable.model_dump_json(indent=1), encoding="utf-8", newline="\n")
    return path


def load_detections(directory: Path) -> DetectionRun:
    path = directory / DETECTIONS_FILE
    if not path.is_file():
        raise FileNotFoundError(f"no {path}. Run the detect command on this scene first.")
    return DetectionRun.model_validate_json(path.read_text(encoding="utf-8"))
