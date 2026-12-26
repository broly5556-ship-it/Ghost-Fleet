"""Labelled Sentinel-1 images from OSSDD: for training YOLO and for benchmarking.

OSSDD (Open SAR Ship Detection Dataset, https://arxiv.org/abs/2608.01963) holds about 15,000 VV+VH
cut-outs of Sentinel-1 GRD images at 10 m, the same product Ghost Fleet uses, with a box around
every ship. Its labels are licensed CC BY-NC-SA 4.0, so weights trained on it are for
non-commercial use.
"""

from __future__ import annotations

import io
import json
import logging
import tarfile
import warnings
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
from rasterio.errors import NotGeoreferencedWarning
from rasterio.io import MemoryFile

from src.ingestion.http import HttpClient
from src.vision.detector import Chip
from src.vision.preprocess import to_network_image

logger = logging.getLogger(__name__)

_SHARDS = (
    "https://huggingface.co/datasets/sylviaHoch/OpenSARShip-Ship-Detection-Dataset"
    "/resolve/main/webdataset"
)
OSSDD_PIXEL_M = 10.0
TRAINING_SIZE = 704
"""Image size for training. OSSDD's are 700 or 512 pixels and YOLO needs a multiple of 32."""
_YOLO_GREY = 114
"""What Ultralytics itself pads with."""


@dataclass(frozen=True)
class LabelledChip:
    """A radar image and the ships in it."""

    name: str
    chip: Chip
    ships: npt.NDArray[np.float64]
    """One row per ship: ``row_min, col_min, row_max, col_max`` in pixels."""
    land_fraction: float


def download_shard(
    split: str, number: int, directory: Path, http: HttpClient | None = None
) -> Path:
    """Download one OSSDD archive (about 500 MB) once. ``split`` is train, val or test."""
    if split not in {"train", "val", "test"}:
        raise ValueError(f"unknown split: {split}")
    path = directory / f"{split}-{number:06d}.tar"
    if not path.is_file():
        (http or HttpClient()).download(f"{_SHARDS}/{split}/{path.name}", path)
    return path


def read_shard(path: Path) -> Iterator[LabelledChip]:
    """Read the images in an OSSDD archive one at a time, without unpacking it to disk."""
    waiting: dict[str, dict[str, bytes]] = defaultdict(dict)
    needed = {"vv.tif", "vh.tif", "aabb.txt", "meta.json"}
    with tarfile.open(path) as archive:
        for member in archive:
            name, _, kind = member.name.partition(".")
            if kind not in needed:
                continue
            content = archive.extractfile(member)
            if content is None:
                continue
            files = waiting[name]
            files[kind] = content.read()
            if files.keys() >= needed:
                image = _labelled_chip(name, waiting.pop(name))
                if image is not None:
                    yield image
    if waiting:
        raise ValueError(f"{path} is incomplete: {len(waiting)} images have missing files")


def _labelled_chip(name: str, files: dict[str, bytes]) -> LabelledChip | None:
    vv, vh = (_power(files[f"{band}.tif"]) for band in ("vv", "vh"))
    # First line: number of ships. Then: index, min x, min y, max x, max y, centre x, centre y.
    lines = [line.split() for line in files["aabb.txt"].decode().splitlines() if line.strip()]
    corners = np.array([line[1:5] for line in lines[1:]], np.float64).reshape(-1, 4)
    if len(corners) != int(lines[0][0]):
        # A few files announce more ships than they list. Such an image would teach YOLO that the
        # unlisted ship is sea, and count finding it as a mistake.
        logger.warning("skipped %s: %d of %s ships are labelled", name, len(corners), lines[0][0])
        return None
    left, top, right, bottom = corners.T
    return LabelledChip(
        name=name,
        chip=Chip(vv, vh, np.zeros(vv.shape, np.bool_), OSSDD_PIXEL_M),
        # The last row and column belong to the ship, so its box ends one pixel further.
        ships=np.stack([top, left, bottom + 1, right + 1], axis=1),
        land_fraction=float(json.loads(files["meta.json"])["land_fraction"]),
    )


def _power(tiff: bytes) -> npt.NDArray[np.float32]:
    """Amplitude to linear power. The processor writes zero or less where data is unusable."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)  # They have no coordinates.
        with MemoryFile(io.BytesIO(tiff)) as memory, memory.open() as source:
            amplitude = source.read(1).astype(np.float32)
    return np.where(amplitude > 0, amplitude**2, np.nan).astype(np.float32)


def write_yolo_dataset(shards: dict[str, Iterable[Path]], directory: Path) -> Path:
    """Convert OSSDD archives to an Ultralytics dataset and return its ``data.yaml``.

    ``shards`` maps ``train`` and ``val`` to archives. Images go through the same
    :func:`to_network_image` as real scenes, and are padded to ``TRAINING_SIZE`` instead of being
    resized, so that a pixel is 10 m in training as well as in use.
    """
    import cv2

    for split, paths in shards.items():
        images, labels = directory / "images" / split, directory / "labels" / split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        for path in paths:
            for item in read_shard(path):
                image = to_network_image(item.chip.vv, item.chip.vh)
                height, width = image.shape[:2]
                padding = ((0, TRAINING_SIZE - height), (0, TRAINING_SIZE - width), (0, 0))
                image = np.pad(image, padding, constant_values=_YOLO_GREY)
                # OpenCV, like YoloDetector, keeps the channel order that Ultralytics expects.
                if not cv2.imwrite(str(images / f"{item.name}.png"), image):
                    raise OSError(f"could not write an image to {images}")
                lines = [
                    f"0 {(left + right) / 2:.6f} {(top + bottom) / 2:.6f} "
                    f"{right - left:.6f} {bottom - top:.6f}\n"
                    for top, left, bottom, right in item.ships / TRAINING_SIZE
                ]
                (labels / f"{item.name}.txt").write_text("".join(lines), encoding="utf-8")
    config = directory / "data.yaml"
    # JSON is valid YAML, and it escapes Windows paths correctly.
    config.write_text(
        json.dumps(
            {
                "path": str(directory.resolve()),
                "train": "images/train",
                "val": "images/val",
                "names": {0: "ship"},
            }
        ),
        encoding="utf-8",
    )
    return config
