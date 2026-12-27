"""Command line of Ghost Fleet. Run ``python -m src.cli --help``."""

from __future__ import annotations

import argparse
import logging
import re
import sys
import webbrowser
from collections.abc import Sequence
from datetime import UTC, datetime, time, timedelta
from pathlib import Path

from src.config import Settings
from src.contracts import BoundingBox, OrbitDirection, SARScene, TimeWindow
from src.geo import geodesic_distance_m
from src.ingestion.errors import IngestionError
from src.ingestion.mock_provider import (
    ReplayAISProvider,
    SyntheticTruth,
    generate_synthetic_dataset,
)
from src.ingestion.sar_client import SentinelHubProvider, load_scene
from src.logging_setup import configure_logging
from src.pipeline.areas import DEFAULT_AREAS_FILE, AISSource, Area, load_areas
from src.pipeline.exporters import export, load_detections, save_detections
from src.pipeline.runner import (
    DEFAULT_LOOKBACK,
    Analysis,
    Coastline,
    DetectionRun,
    analyse,
    choose_coastline,
    detect,
    fetch_ais,
    find_scenes,
    fixed_objects,
    load_zones,
)
from src.vision.cfar_detector import CfarDetector
from src.vision.detector import Detector, YoloDetector
from src.vision.land_mask import DEFAULT_BUFFER_M
from src.viz.map_builder import save_map

MAP_FILE = "map.html"


class UsageError(Exception):
    """The command cannot run as it was typed."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="Find ships that show up on satellite radar but not on AIS.",
    )
    parser.add_argument("--verbose", action="store_true", help="show the log of every step")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    folders = argparse.ArgumentParser(add_help=False)
    folders.add_argument(
        "--data", type=Path, default=Path("data"), help="folder for downloads (default: data)"
    )
    folders.add_argument(
        "--out", type=Path, default=Path("results"), help="folder for results (default: results)"
    )

    where = argparse.ArgumentParser(add_help=False)
    where.add_argument("--area", help="name of an area in the areas file")
    where.add_argument(
        "--bbox", type=float, nargs=4, metavar=("WEST", "SOUTH", "EAST", "NORTH"),
        help="use this box in degrees instead of the box of a named area",
    )  # fmt: skip
    where.add_argument(
        "--areas", type=Path, default=DEFAULT_AREAS_FILE, help="YAML or JSON file with areas"
    )

    when = argparse.ArgumentParser(add_help=False)
    when.add_argument("--from", dest="start", required=True, type=_day, metavar="YYYY-MM-DD")
    when.add_argument(
        "--to", dest="end", type=_day, metavar="YYYY-MM-DD",
        help="last day, included (default: the same day)",
    )  # fmt: skip
    when.add_argument("--orbit", choices=["ascending", "descending"])

    ais = argparse.ArgumentParser(add_help=False)
    ais.add_argument(
        "--ais", type=AISSource, choices=list(AISSource), help="source of ship positions"
    )
    ais.add_argument(
        "--lookback", type=float, default=DEFAULT_LOOKBACK.total_seconds() / 3600, metavar="HOURS",
        help="hours of AIS before the image, to notice ships that went dark (default: 12)",
    )  # fmt: skip

    finding = argparse.ArgumentParser(add_help=False)
    finding.add_argument("--detector", choices=["cfar", "yolo"], default="cfar")
    finding.add_argument("--weights", type=Path, default=Path("models/best.pt"))
    finding.add_argument(
        "--coastline", type=Path, nargs="+", default=[], help="files with land polygons"
    )
    finding.add_argument(
        "--coast-buffer", type=float, metavar="METRES",
        help="ignore targets this close to land (default: 150, or 1500 without --coastline)",
    )  # fmt: skip

    judging = argparse.ArgumentParser(add_help=False)
    judging.add_argument("--mpa", type=Path, nargs="+", default=[], help="protected area files")
    judging.add_argument("--eez", type=Path, nargs="+", default=[], help="economic zone files")
    judging.add_argument(
        "--structures", type=Path, nargs="+", default=[], help="files with platforms, turbines etc."
    )
    judging.add_argument(
        "--min-confidence", type=float, help="how sure a detection must be to become a suspect"
    )

    scenes = argparse.ArgumentParser(add_help=False)
    scenes.add_argument(
        "scenes", type=Path, nargs="+", help=".scene.json files, or folders holding them"
    )

    def add(name: str, text: str, *parents: argparse.ArgumentParser) -> argparse.ArgumentParser:
        return commands.add_parser(name, help=text, description=text, parents=[*parents])

    demo = add(
        "demo", "Try everything on an invented scene, offline and without accounts.", folders
    )
    demo.add_argument("--seed", type=int, default=7)
    demo.add_argument("--open", action="store_true", help="open the map in the browser")
    add("ingest", "Download radar images and AIS.", folders, where, when, ais)
    add("detect", "Find the ships in downloaded radar images.", folders, where, finding, scenes)
    add(
        "match", "Compare the ships found with AIS, and make the map.",
        folders, where, ais, judging, scenes,
    )  # fmt: skip
    add(
        "run", "Do all of it: ingest, detect and match.",
        folders, where, when, ais, finding, judging,
    )  # fmt: skip
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(logging.INFO if args.verbose else logging.WARNING)
    commands = {
        "demo": _demo,
        "ingest": _ingest,
        "detect": _detect,
        "match": _match,
        "run": _run,
    }
    try:
        return commands[args.command](args)
    except (UsageError, IngestionError, OSError, ValueError, ImportError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


# --- Commands --------------------------------------------------------------------------------


def _demo(args: argparse.Namespace) -> int:
    dataset = generate_synthetic_dataset(args.data / "synthetic", args.seed)
    coastline = Coastline(files=(dataset.land_path,), buffer_m=DEFAULT_BUFFER_M)
    run = detect(dataset.scene, CfarDetector(), coastline)
    ais = ReplayAISProvider(dataset.directory).fetch_for_scene(
        dataset.scene, lookback=timedelta(hours=11)
    )
    analysis = analyse(dataset.scene, run, ais)
    page = _save(analysis, args.out)
    right, total = check_against_truth(analysis, dataset.truth)
    print(f"Answer key: {right} of {total} ships judged correctly.")
    if args.open:
        webbrowser.open(page.resolve().as_uri())
    return 0


def _ingest(args: argparse.Namespace) -> int:
    source, lookback = _ais_source(args), _lookback(args)
    scenes = _download_scenes(args)
    settings = Settings.from_env()
    failed = 0
    for scene, path in scenes:
        try:
            ais = fetch_ais(scene, source, args.data, settings, lookback)
        except IngestionError as error:
            failed += 1
            print(f"{scene.scene_id}: no AIS. {error}", file=sys.stderr)
            continue
        print(f"{path}: {ais['mmsi'].nunique()} ships on AIS")
    return 1 if failed else 0


def _detect(args: argparse.Namespace) -> int:
    scenes = [load_scene(path) for path in find_scenes(args.scenes)]
    _detect_all(args, scenes)
    return 0


def _match(args: argparse.Namespace) -> int:
    scenes = [load_scene(path) for path in find_scenes(args.scenes)]
    return _match_all(args, [(s, load_detections(_folder(args.out, s))) for s in scenes])


def _run(args: argparse.Namespace) -> int:
    _check_before_downloading(args)
    scenes = [scene for scene, _ in _download_scenes(args)]
    return _match_all(args, _detect_all(args, scenes))


def _check_before_downloading(args: argparse.Namespace) -> None:
    """Find mistakes in the options of later steps while they have cost no time or quota yet."""
    _ais_source(args)
    _lookback(args)
    if args.min_confidence is not None and not 0 <= args.min_confidence <= 1:
        raise UsageError("--min-confidence must be between 0 and 1")
    for file in (*args.coastline, *args.mpa, *args.eez, *args.structures):
        if not file.is_file():
            raise UsageError(f"there is no file {file}")
    if args.detector == "yolo" and not args.weights.is_file():
        raise UsageError(f"there are no YOLO weights at {args.weights}. See --weights")


# --- Steps -----------------------------------------------------------------------------------


def _download_scenes(args: argparse.Namespace) -> list[tuple[SARScene, Path]]:
    area = _area(args)
    if area is None:
        raise UsageError("say where to look with --area or --bbox")
    end = args.end or args.start
    if end < args.start:
        raise UsageError("--to is before --from")
    window = TimeWindow(start=args.start, end=datetime.combine(end, time.max, UTC))
    orbit = OrbitDirection(args.orbit.upper()) if args.orbit else None
    provider = SentinelHubProvider.from_settings(Settings.from_env(), args.data / "scenes")
    scenes = provider.fetch_scenes(area.bbox, window, orbit)
    if not scenes:
        raise UsageError(
            "Sentinel-1 did not image this area on those days. It passes every few days near "
            "land and rarely far out at sea, so try a longer period."
        )
    print(f"{len(scenes)} radar image(s)")
    return [(scene, scene.raster_path.with_suffix(".scene.json")) for scene in scenes]


def _detect_all(
    args: argparse.Namespace, scenes: Sequence[SARScene]
) -> list[tuple[SARScene, DetectionRun]]:
    area = _area(args)
    files = args.coastline or (area.coastline if area else ())
    coastline = choose_coastline(files, args.coast_buffer, args.data / "coastline")
    detector: Detector = YoloDetector(args.weights) if args.detector == "yolo" else CfarDetector()
    found = []
    for scene in scenes:
        run = detect(scene, detector, coastline)
        path = save_detections(run, _folder(args.out, scene))
        print(f"{path}: {len(run.ships)} targets at sea, {len(run.coastal)} on or near land")
        found.append((scene, run))
    return found


def _match_all(args: argparse.Namespace, runs: Sequence[tuple[SARScene, DetectionRun]]) -> int:
    area = _area(args)
    source, lookback = _ais_source(args), _lookback(args)
    settings = Settings.from_env()
    structures = fixed_objects(runs, args.structures or (area.structures if area else ()))
    failed = 0
    for scene, run in runs:
        try:
            ais = fetch_ais(scene, source, args.data, settings, lookback)
        except IngestionError as error:
            # Without AIS every ship would be a suspect, so there is nothing useful to show.
            failed += 1
            print(f"{scene.scene_id}: skipped, no AIS. {error}", file=sys.stderr)
            continue
        zones = load_zones(
            args.mpa or (area.mpa if area else ()),
            args.eez or (area.eez if area else ()),
            near=scene.bounds_wgs84,
        )
        analysis = analyse(scene, run, ais, zones, structures, args.min_confidence)
        _save(analysis, args.out)
    return 1 if failed else 0


def _save(analysis: Analysis, out: Path) -> Path:
    """Write the files and the map of one scene, and print the outcome."""
    folder = _folder(out, analysis.scene)
    save_detections(analysis.detection_run, folder)
    export(analysis, folder)
    page = save_map(analysis, folder / MAP_FILE)

    funnel = analysis.funnel
    print(f"\n{analysis.scene.scene_id}, {analysis.scene.t_sar:%Y-%m-%d %H:%M} UTC")
    print(f"  {funnel['raw']:>5} radar targets, {funnel['after_land_mask']} of them at sea")
    print(f"  {funnel['matched']:>5} matched with a ship on AIS")
    print(f"  {funnel['inconclusive']:>5} inconclusive")
    print(f"  {funnel['ghosts']:>5} suspected ghosts")
    suspects = [result for result in analysis.results if result.ghost_risk_score is not None]
    if suspects:
        print("\n   risk      latitude   longitude   length")
    for result in suspects[:10]:
        hull = analysis.hulls[result.detection_id or ""]
        print(
            f"  {result.ghost_risk_score:>5.1f}  {hull.lat:>12.5f}{hull.lon:>12.5f}"
            f"  {hull.length_m:>5.0f} m"
        )
    if len(suspects) > 10:
        print(f"  and {len(suspects) - 10} more")
    print(f"\nMap and data: {page.resolve()}")
    return page


def check_against_truth(analysis: Analysis, truth: SyntheticTruth) -> tuple[int, int]:
    """Count the ships of an invented scene that got the right verdict and the right MMSI."""
    verdicts = {result.detection_id: result for result in analysis.results}
    visible = [vessel for vessel in truth.vessels if vessel.apparent_lat is not None]
    right = 0
    for vessel in visible:
        drawn = (vessel.apparent_lat or 0.0, vessel.apparent_lon or 0.0)
        nearest = min(
            analysis.hulls.values(),
            key=lambda hull: geodesic_distance_m((hull.lat, hull.lon), drawn),
            default=None,
        )
        if nearest is None or geodesic_distance_m((nearest.lat, nearest.lon), drawn) > 100:
            continue
        verdict = verdicts[nearest.detection_id]
        right += (
            verdict.category is vessel.expected_category
            and (verdict.mmsi or verdict.dark_event_mmsi) == vessel.mmsi
        )
    return right, len(visible)


# --- Options ---------------------------------------------------------------------------------


def _day(text: str) -> datetime:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        raise argparse.ArgumentTypeError(f"'{text}' is not a date like 2026-06-30")
    try:
        return datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=UTC)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"'{text}' is not a date like 2026-06-30") from error


def _area(args: argparse.Namespace) -> Area | None:
    """The chosen area. ``--bbox`` replaces the box of a named area, or stands on its own."""
    box = None
    if args.bbox:
        west, south, east, north = args.bbox
        box = BoundingBox(west=west, south=south, east=east, north=north)
    if args.area is None:
        return Area(name="custom", bbox=box) if box else None
    areas = load_areas(args.areas)
    if args.area not in areas:
        raise UsageError(f"there is no area '{args.area}'. Choose from: {', '.join(areas)}")
    area = areas[args.area]
    return area.model_copy(update={"bbox": box}) if box else area


def _ais_source(args: argparse.Namespace) -> AISSource:
    area = _area(args)
    source: AISSource | None = args.ais or (area.ais if area else None)
    if source is None:
        raise UsageError("say where ship positions come from with --ais gfw, noaa, dma or spire")
    return source


def _lookback(args: argparse.Namespace) -> timedelta:
    if not 0 <= args.lookback <= 24 * 7:
        raise UsageError("--lookback must be between 0 and 168 hours")
    return timedelta(hours=args.lookback)


def _folder(out: Path, scene: SARScene) -> Path:
    """One folder per raster, because one satellite pass can be downloaded for several areas."""
    return out / scene.raster_path.stem


if __name__ == "__main__":
    sys.exit(main())
