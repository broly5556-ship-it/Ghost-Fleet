"""Compare detectors on labelled Sentinel-1 images from the OSSDD test set.

CFAR was tuned with the validation set and test archives 3 and 9, so score it on others.

    python -m src.vision.benchmark
    python -m src.vision.benchmark --weights models/best.pt

The first run downloads about 500 MB to ``data/ossdd/``.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np

from src.vision.cfar_detector import CfarDetector
from src.vision.detector import Detector, YoloDetector
from src.vision.labelled_data import LabelledChip, download_shard, read_shard

_REACH_PX = 3.0
"""A detection counts as a ship if it comes this close to the ship's box."""


@dataclass(frozen=True)
class Score:
    """How a detector did when only detections of at least ``min_confidence`` count."""

    min_confidence: float
    ships: int
    found: int
    extra: int
    """Detections with no labelled ship. Some are real small boats that the labels leave out."""

    @property
    def recall(self) -> float:
        """Share of the ships that were found."""
        return self.found / self.ships if self.ships else 1.0

    @property
    def precision(self) -> float:
        """Share of the detections that are labelled ships."""
        reported = self.found + self.extra
        return self.found / reported if reported else 1.0


def score_detector(
    detector: Detector,
    images: Iterable[LabelledChip],
    confidences: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 0.9),
) -> list[Score]:
    """Run a detector once and count ships found and false alarms at several confidence levels.

    Each ship can be claimed once, by the most confident detection near it. A second detection of
    the same ship is a false alarm, because it would become a second vessel.
    """
    ships = 0
    results: list[tuple[float, bool]] = []
    for image in images:
        ships += len(image.ships)
        claimed: set[int] = set()
        for d in sorted(detector.detect(image.chip), key=lambda d: -d.confidence):
            near = np.flatnonzero(
                (d.row_min < image.ships[:, 2] + _REACH_PX)
                & (d.row_max > image.ships[:, 0] - _REACH_PX)
                & (d.col_min < image.ships[:, 3] + _REACH_PX)
                & (d.col_max > image.ships[:, 1] - _REACH_PX)
            )
            free = [int(index) for index in near if int(index) not in claimed]
            claimed.update(free[:1])
            results.append((d.confidence, bool(free)))
    return [
        Score(
            level,
            ships,
            found=sum(hit for confidence, hit in results if confidence >= level),
            extra=sum(not hit for confidence, hit in results if confidence >= level),
        )
        for level in confidences
    ]


def main(arguments: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score CFAR, and YOLO if you have weights.")
    parser.add_argument("--weights", type=Path, help="YOLO weights (.pt)")
    parser.add_argument("--data", type=Path, default=Path("data/ossdd"))
    parser.add_argument("--shard", type=int, default=12, help="test archive, 0 to 15")
    parser.add_argument("--images", type=int, default=200)
    options = parser.parse_args(arguments)

    archive = download_shard("test", options.shard, options.data)
    # OSSDD has no coastline files, so images with land would only measure the missing land mask.
    images = [i for i in islice(read_shard(archive), options.images) if i.land_fraction == 0]
    detectors: list[Detector] = [CfarDetector()]
    if options.weights:
        detectors.append(YoloDetector(options.weights, min_confidence=0.05))
    print(f"{len(images)} open-sea images, {sum(len(i.ships) for i in images)} labelled ships\n")
    print("detector  confidence  ships found  extra detections  recall  precision")
    for detector in detectors:
        for score in score_detector(detector, images):
            print(
                f"{detector.kind:8}  {score.min_confidence:10.2f}  {score.found:11}  "
                f"{score.extra:16}  {score.recall:6.1%}  {score.precision:9.1%}"
            )


if __name__ == "__main__":
    main()
