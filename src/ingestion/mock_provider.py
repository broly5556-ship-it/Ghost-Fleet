"""Offline mode: a synthetic scene generator, and providers that replay files from disk.

Create a dataset with ``python -m src.ingestion.mock_provider``. Everything in it is invented.
The MMSIs start with 200, which is not assigned to any country, and the flags use codes
reserved for private use, so no synthetic ghost can be mistaken for a real vessel.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin

from src.contracts import (
    BoundingBox,
    Contract,
    Latitude,
    Longitude,
    MatchCategory,
    Mmsi,
    OrbitDirection,
    SARScene,
    TimeWindow,
)
from src.geo import (
    KNOT_MPS,
    destination,
    latlon_to_pixel,
    pad_bbox,
    pixel_to_latlon,
    project,
    sar_azimuth_shift_m,
    unproject_bounds,
    utm_crs,
)
from src.ingestion.ais_client import DEFAULT_MARGIN_M, AISProvider, normalize_ais
from src.ingestion.errors import DataUnavailableError
from src.ingestion.sar_client import (
    SCENE_SUFFIX,
    SARProvider,
    load_scene,
    save_scene_metadata,
)
from src.logging_setup import configure_logging, log_event

logger = logging.getLogger(__name__)

Image = npt.NDArray[np.float32]


# --- Replay from disk -----------------------------------------------------------------------


class AISCoverage(Contract):
    """What an AIS file on disk covers. Outside it, a missing vessel means nothing."""

    source: str
    bbox: BoundingBox
    window: TimeWindow


def save_ais(directory: Path, name: str, frame: pd.DataFrame, coverage: AISCoverage) -> Path:
    """Store a normalised AIS table with a description of what it covers."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.ais.csv"
    frame.to_csv(path, index=False, date_format="%Y-%m-%dT%H:%M:%S.%fZ", lineterminator="\n")
    path.with_suffix(".json").write_text(coverage.model_dump_json(indent=2), encoding="utf-8")
    return path


class ReplayAISProvider(AISProvider):
    """Serve AIS from disk, optionally filling the folder from a live provider.

    With ``upstream``, areas and times not on disk are fetched once and stored. Without it, they
    raise ``DataUnavailableError``. Keep one folder per live provider.
    """

    name = "replay"

    def __init__(self, directory: Path, upstream: AISProvider | None = None) -> None:
        self._directory = directory
        self._upstream = upstream

    def _fetch(self, bbox: BoundingBox, window: TimeWindow) -> pd.DataFrame:
        for path in sorted(self._directory.glob("*.ais.json")):
            coverage = AISCoverage.model_validate_json(path.read_text(encoding="utf-8"))
            if coverage.bbox.contains(bbox) and coverage.window.contains(window):
                raw = pd.read_csv(path.with_suffix(".csv"), dtype={"mmsi": "string"})
                return normalize_ais(raw, coverage.source)
        if self._upstream is None:
            raise DataUnavailableError(
                f"no AIS file in {self._directory} covers {bbox.as_tuple()} from "
                f"{window.start.isoformat()} to {window.end.isoformat()}"
            )
        frame = self._upstream.fetch(bbox, window)
        coverage = AISCoverage(source=self._upstream.name, bbox=bbox, window=window)
        digest = hashlib.sha256(coverage.model_dump_json().encode()).hexdigest()[:12]
        save_ais(self._directory, f"{self._upstream.name}_{digest}", frame, coverage)
        return frame


class ReplaySARProvider(SARProvider):
    """Serve scenes already on disk, whether synthetic or downloaded from Sentinel Hub."""

    name = "replay"

    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def fetch_scenes(
        self, aoi: BoundingBox, window: TimeWindow, orbit: OrbitDirection | None = None
    ) -> list[SARScene]:
        paths = sorted(self._directory.glob(f"*{SCENE_SUFFIX}"))
        if not paths:
            raise DataUnavailableError(f"no {SCENE_SUFFIX} files in {self._directory}")
        scenes = [
            scene
            for scene in map(load_scene, paths)
            if scene.bounds_wgs84.intersects(aoi)
            and window.start <= scene.acquisition_start_utc <= window.end
            and orbit in (None, scene.orbit_direction)
        ]
        return sorted(scenes, key=lambda scene: (scene.acquisition_start_utc, scene.scene_id))


# --- Ground truth ---------------------------------------------------------------------------


class TruthVessel(Contract):
    """What is really there, and what a perfect pipeline would conclude."""

    name: str
    scenario: str
    expected_category: MatchCategory
    mmsi: Mmsi | None
    """The vessel's own MMSI. For a dark event, the one it stopped broadcasting."""
    lat: Latitude
    lon: Longitude
    sog_knots: float
    cog_deg: float
    length_m: float
    width_m: float

    in_scene: bool
    apparent_lat: Latitude | None = None
    apparent_lon: Longitude | None = None
    apparent_row: float | None = None
    apparent_col: float | None = None
    """Where radar draws the hull, which is not where a moving hull is."""
    azimuth_shift_m: float = 0.0


class TruthClutter(Contract):
    """Bright coastal target that must not become a ghost."""

    kind: str
    row: float
    col: float
    lat: Latitude
    lon: Longitude
    length_m: float
    width_m: float


class SyntheticTruth(Contract):
    scene_id: str
    seed: int
    vessels: tuple[TruthVessel, ...]
    clutter: tuple[TruthClutter, ...]


@dataclass(frozen=True)
class SyntheticDataset:
    """Paths and objects of a generated dataset."""

    directory: Path
    scene: SARScene
    truth: SyntheticTruth
    ais_path: Path
    land_path: Path
    truth_path: Path


# --- Scenario definition --------------------------------------------------------------------


@dataclass(frozen=True)
class _Vessel:
    name: str
    scenario: str
    expected: MatchCategory
    row: float
    col: float
    sog: float
    cog: float
    length: float
    width: float
    mmsi: str | None = None
    vessel_type: str | None = None
    ping_minutes: tuple[float, ...] = field(default=())
    """AIS ping times in minutes relative to ``t_SAR``."""


_SIZE = 2048
_PIXEL_M = 10.0
_CENTER = (-1.8, -92.2)  # open Pacific, south-west of the Galapagos
_START = datetime(2026, 3, 15, 11, 52, 4, tzinfo=UTC)
_DURATION = timedelta(seconds=25)
_HEADING = 192.0  # descending pass near the equator
_INCIDENCE = 38.0
_LOOKS = 4.4  # equivalent number of looks of an IW GRDH product
_AIS_BEFORE = timedelta(hours=12)
_AIS_AFTER = timedelta(minutes=30)

_LEGAL = MatchCategory.MATCHED_LEGAL
_GHOST = MatchCategory.SUSPECTED_GHOST

# Rows and columns are true positions at t_SAR.
_VESSELS = (
    _Vessel("anchored-cargo", "stationary legal ship", _LEGAL, 1500, 420, 0.0, 0, 140, 22,
            "200000001", "CARGO", (-27, -21, -15, -9, -3, 3, 9, 15, 21, 27)),
    _Vessel("fast-reefer", "fast legal ship, last ping 10 minutes before the pass", _LEGAL,
            1050, 900, 15.0, 95, 110, 17, "200000002", "CARRIER", (-28, -22, -16, -10)),
    _Vessel("transiting-tanker", "moving legal ship with pings on both sides", _LEGAL,
            1750, 1300, 11.0, 310, 180, 30, "200000003", "TANKER", (-24, -14, -4, 5, 15, 25)),
    _Vessel("passing-north", "two legal ships passing close together", _LEGAL,
            620, 480, 8.0, 85, 60, 11, "200000004", "FISHING", (-19, -11, -4, 3, 12, 20)),
    _Vessel("passing-south", "two legal ships passing close together", _LEGAL,
            662, 486, 8.0, 265, 45, 9, "200000005", "FISHING", (-17, -10, -3, 4, 11, 22)),
    _Vessel("small-longliner", "small legal boat", _LEGAL, 1230, 1650, 3.0, 200, 24, 6,
            "200000006", "FISHING", (-25, -13, -2, 8, 19)),
    _Vessel("edge-arrival", "legal ship whose pings are all outside the AOI", _LEGAL,
            900, 140, 13.0, 90, 85, 14, "200000007", "CARGO", (-26, -19, -12)),
    _Vessel("margin-only", "legal ship outside the image, inside the AIS margin",
            MatchCategory.AIS_ONLY, 1300, -350, 9.0, 0, 95, 15,
            "200000008", "CARGO", (-15, -5, 5, 15)),
    _Vessel("ghost-large", "dark vessel that never broadcast", _GHOST, 1420, 960, 0.5, 40, 68, 12),
    _Vessel("ghost-small", "small dark boat", _GHOST, 1850, 700, 0.0, 65, 19, 5),
    _Vessel("ghost-moving", "dark vessel under way", _GHOST, 260, 700, 9.0, 120, 48, 9),
    _Vessel("went-dark", "vessel that stopped broadcasting 3 hours before the pass",
            MatchCategory.DARK_EVENT_CORROBORATED, 1600, 1720, 0.8, 150, 55, 10,
            "200000009", "FISHING", tuple(float(m) for m in range(-600, -179, 10))),
)  # fmt: skip

# An invented island in the north-east corner, as (row, col) vertices.
_COAST = (
    (-1, 1330), (90, 1300), (170, 1390), (260, 1370), (330, 1460), (400, 1445), (470, 1560),
    (560, 1600), (610, 1720), (590, 1830), (680, 1900), (700, 2049), (-1, 2049),
)  # fmt: skip

# (kind, row, col, bearing, length, width). Those off the coast are within 150 m of it.
_CLUTTER = (
    ("building", 120, 1420, 20, 60, 40),
    ("building", 300, 1500, 70, 80, 30),
    ("dock", 465, 1552, 225, 110, 20),
    ("rock", 568, 1598, 0, 25, 25),
    ("rock", 252, 1364, 45, 30, 20),
)


# --- Generator ------------------------------------------------------------------------------


def generate_synthetic_dataset(directory: Path, seed: int = 7) -> SyntheticDataset:
    """Write a scene, its AIS log, coastline and ground truth. The same seed gives the same data."""
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    scene = _blank_scene(directory)

    land_mask = rasterize(
        [({"type": "Polygon", "coordinates": [[(c, r) for r, c in (*_COAST, _COAST[0])]]}, 1)],
        out_shape=(_SIZE, _SIZE),
    ).astype(bool)
    vv = np.where(land_mask, 0.11, 0.012).astype(np.float32)
    vh = np.where(land_mask, 0.022, 0.0016).astype(np.float32)
    for band in (vv, vh):
        band *= rng.gamma(_LOOKS, 1 / _LOOKS, band.shape).astype(np.float32)

    clutter = []
    for kind, row, col, bearing, length, width in _CLUTTER:
        _draw_target(vv, vh, scene, row, col, bearing, length, width, rng)
        lat, lon = pixel_to_latlon(scene, row, col)
        clutter.append(
            TruthClutter(
                kind=kind, row=row, col=col, lat=lat, lon=lon, length_m=length, width_m=width
            )
        )

    vessels = []
    pings: list[dict[str, Any]] = []
    for spec in _VESSELS:
        vessel = _place(scene, spec)
        vessels.append(vessel)
        pings.extend(_pings(scene, spec, vessel, rng))
        if vessel.apparent_row is not None and vessel.apparent_col is not None:
            _draw_target(
                vv, vh, scene, vessel.apparent_row, vessel.apparent_col,
                spec.cog, spec.length, spec.width, rng,
            )  # fmt: skip

    _write_raster(scene, vv, vh)
    save_scene_metadata(scene)

    coverage = AISCoverage(
        source="synthetic",
        # Slightly more than the default margin, so that rounding cannot push a query outside.
        bbox=pad_bbox(scene.bounds_wgs84, DEFAULT_MARGIN_M + 100),
        window=TimeWindow.around(scene.t_sar, before=_AIS_BEFORE, after=_AIS_AFTER),
    )
    ais_path = save_ais(
        directory, "synthetic", normalize_ais(pd.DataFrame(pings), "synthetic"), coverage
    )

    ring = [pixel_to_latlon(scene, row, col)[::-1] for row, col in (*_COAST, _COAST[0])]
    land_path = directory / "synthetic_land.geojson"
    land = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"name": "Synthetic island", "synthetic": True},
                "geometry": {"type": "Polygon", "coordinates": [ring]},
            }
        ],
    }
    land_path.write_text(json.dumps(land, indent=2), encoding="utf-8")

    truth = SyntheticTruth(
        scene_id=scene.scene_id, seed=seed, vessels=tuple(vessels), clutter=tuple(clutter)
    )
    truth_path = directory / "synthetic_truth.json"
    truth_path.write_text(truth.model_dump_json(indent=2), encoding="utf-8")
    log_event(
        logger,
        logging.INFO,
        "synthetic_dataset_written",
        directory=directory,
        hulls=sum(vessel.in_scene for vessel in vessels),
        clutter=len(clutter),
        ais_pings=len(pings),
    )
    return SyntheticDataset(directory, scene, truth, ais_path, land_path, truth_path)


def _blank_scene(directory: Path) -> SARScene:
    crs = utm_crs(*_CENTER)
    x, y = project(*_CENTER, crs)
    half = _SIZE * _PIXEL_M / 2
    left = round((x - half) / _PIXEL_M) * _PIXEL_M
    top = round((y + half) / _PIXEL_M) * _PIXEL_M
    bounds = (left, top - 2 * half, left + 2 * half, top)
    return SARScene(
        scene_id="SYNTHETIC_IW_GRDH_1SDV_" + _START.strftime("%Y%m%dT%H%M%S"),
        source="synthetic",
        is_synthetic=True,
        platform="SYNTHETIC",
        acquisition_start_utc=_START,
        acquisition_end_utc=_START + _DURATION,
        orbit_direction=OrbitDirection.DESCENDING,
        platform_heading_deg=_HEADING,
        incidence_angle_deg=_INCIDENCE,
        crs=crs,
        transform=tuple(from_origin(left, top, _PIXEL_M, _PIXEL_M))[:6],
        width=_SIZE,
        height=_SIZE,
        pixel_size_x_m=_PIXEL_M,
        pixel_size_y_m=_PIXEL_M,
        bounds_wgs84=unproject_bounds(bounds, crs),
        valid_data_fraction=1.0,
        raster_path=directory / "synthetic.tif",
    )


def _place(scene: SARScene, spec: _Vessel) -> TruthVessel:
    """Work out where a vessel is and where the radar draws it."""
    lat, lon = pixel_to_latlon(scene, spec.row, spec.col)
    vessel = TruthVessel(
        name=spec.name,
        scenario=spec.scenario,
        expected_category=spec.expected,
        mmsi=spec.mmsi,
        lat=lat,
        lon=lon,
        sog_knots=spec.sog,
        cog_deg=spec.cog,
        length_m=spec.length,
        width_m=spec.width,
        in_scene=0 <= spec.row < scene.height and 0 <= spec.col < scene.width,
    )
    if not vessel.in_scene:
        return vessel
    shift = sar_azimuth_shift_m(spec.sog, spec.cog, _HEADING, _INCIDENCE)
    seen_lat, seen_lon = destination(lat, lon, _HEADING, shift)
    row, col = latlon_to_pixel(scene, seen_lat, seen_lon)
    return vessel.model_copy(
        update={
            "apparent_lat": seen_lat,
            "apparent_lon": seen_lon,
            "apparent_row": row,
            "apparent_col": col,
            "azimuth_shift_m": shift,
        }
    )


def _pings(
    scene: SARScene, spec: _Vessel, vessel: TruthVessel, rng: np.random.Generator
) -> list[dict[str, Any]]:
    """AIS messages along a constant course, with GPS and rounding-sized noise."""
    rows = []
    for minute in spec.ping_minutes:
        distance = spec.sog * KNOT_MPS * minute * 60
        lat, lon = destination(vessel.lat, vessel.lon, spec.cog, distance)
        lat, lon = destination(lat, lon, rng.uniform(0, 360), abs(rng.normal(0, 8)))
        rows.append(
            {
                "mmsi": spec.mmsi,
                "timestamp_utc": scene.t_sar + timedelta(minutes=minute),
                "lat": round(lat, 6),
                "lon": round(lon, 6),
                "sog_knots": round(max(0.0, spec.sog + rng.normal(0, 0.1)), 1),
                "cog_deg": round((spec.cog + rng.normal(0, 0.4)) % 360, 1) % 360,
                "vessel_length_m": spec.length,
                "flag": "XAA" if spec.vessel_type == "FISHING" else "XAB",
                "vessel_type": spec.vessel_type,
            }
        )
    return rows


def _draw_target(
    vv: Image, vh: Image, scene: SARScene, row: float, col: float,
    bearing_deg: float, length_m: float, width_m: float, rng: np.random.Generator,
) -> None:  # fmt: skip
    """Add a hull-shaped bright return, blurred by the radar's roughly 20 m resolution."""
    lat, lon = pixel_to_latlon(scene, row, col)
    ahead_row, ahead_col = latlon_to_pixel(scene, *destination(lat, lon, bearing_deg, 1000))
    norm = math.hypot(ahead_row - row, ahead_col - col)
    along_row, along_col = (ahead_row - row) / norm, (ahead_col - col) / norm

    reach = int((length_m / 2 + 60) / _PIXEL_M) + 1
    row_0, row_1 = max(0, int(row) - reach), min(scene.height, int(row) + reach + 1)
    col_0, col_1 = max(0, int(col) - reach), min(scene.width, int(col) + reach + 1)
    if row_0 >= row_1 or col_0 >= col_1:
        return
    rows, cols = np.mgrid[row_0:row_1, col_0:col_1] + 0.5
    along = ((rows - row) * along_row + (cols - col) * along_col) * _PIXEL_M
    across = ((cols - col) * along_row - (rows - row) * along_col) * _PIXEL_M
    beyond_ends = np.maximum(np.abs(along) - length_m / 2, 0)
    beyond_sides = np.maximum(np.abs(across) - width_m / 2, 0)
    shape = np.exp(-(beyond_ends**2 + beyond_sides**2) / (2 * 9.0**2))

    peak = 0.35 + length_m / 60
    texture = rng.gamma(12, 1 / 12, shape.shape)
    vv[row_0:row_1, col_0:col_1] += (peak * shape * texture).astype(np.float32)
    vh[row_0:row_1, col_0:col_1] += (0.18 * peak * shape * texture).astype(np.float32)


def _write_raster(scene: SARScene, vv: Image, vh: Image) -> None:
    with rasterio.open(
        scene.raster_path,
        "w",
        driver="GTiff",
        width=scene.width,
        height=scene.height,
        count=2,
        dtype="float32",
        crs=scene.crs,
        transform=rasterio.Affine(*scene.transform),
        nodata=math.nan,
        compress="deflate",
        tiled=True,
    ) as target:
        target.write(np.stack([vv, vh]))
        target.descriptions = scene.bands


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the synthetic Ghost Fleet dataset.")
    parser.add_argument("--out", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    configure_logging()
    dataset = generate_synthetic_dataset(args.out, args.seed)
    print(f"\n{'vessel':<19}{'length':>7}{'speed':>8}  {'AIS pings':<10}expected verdict")
    for spec, vessel in zip(_VESSELS, dataset.truth.vessels, strict=True):
        print(
            f"{vessel.name:<19}{vessel.length_m:>5.0f} m{vessel.sog_knots:>5.1f} kn  "
            f"{len(spec.ping_minutes):<10}{vessel.expected_category}"
        )
    print(f"\nWritten to {dataset.directory.resolve()}")


if __name__ == "__main__":
    main()
