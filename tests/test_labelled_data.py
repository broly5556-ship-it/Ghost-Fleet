from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
from rasterio.io import MemoryFile

from src.contracts import DetectorKind
from src.vision import benchmark
from src.vision.detector import Chip, Detector
from src.vision.labelled_data import download_shard, read_shard, write_yolo_dataset
from src.vision.tiling import RawDetection
from tests.conftest import FakeApi


def tiff(amplitude: np.ndarray) -> bytes:
    with MemoryFile() as memory:
        with memory.open(
            driver="GTiff", dtype="float32", count=1, width=amplitude.shape[1],
            height=amplitude.shape[0],
        ) as raster:  # fmt: skip
            raster.write(amplitude.astype(np.float32), 1)
        return bytes(memory.read())


@pytest.fixture
def shard(tmp_path: Path) -> Path:
    """Three images in OSSDD's layout. The last one announces a ship it does not list."""
    rng = np.random.default_rng(0)
    path = tmp_path / "test-000000.tar"
    with tarfile.open(path, "w") as archive:
        for name, count in (("a_1", 1), ("a_2", 0), ("a_3", 2)):
            amplitude = np.sqrt(rng.gamma(4.4, 1000, (128, 128)))
            amplitude[:, 0] = 0
            boxes = "" if count == 0 else "1 40 60 45 71 42 65\r\n"
            if count == 1:
                amplitude[60:72, 40:46] *= 12
            files = {
                "aabb.txt": f"{count} \r\n{boxes}".encode(),
                "mask.tif": b"unused",
                "meta.json": json.dumps({"land_fraction": 0.0}).encode(),
                "vv.tif": tiff(amplitude),
                "vh.tif": tiff(amplitude / 2),
            }
            for kind, content in files.items():
                entry = tarfile.TarInfo(f"{name}.{kind}")
                entry.size = len(content)
                archive.addfile(entry, io.BytesIO(content))
    return path


def test_reads_images_and_boxes_and_skips_incomplete_labels(shard: Path) -> None:
    first, second = read_shard(shard)

    assert first.ships.tolist() == [[60, 40, 72, 46]]
    assert second.ships.shape == (0, 4)
    assert np.isnan(first.chip.vv[:, 0]).all() and np.isfinite(first.chip.vv[:, 1:]).all()
    # Amplitude is squared: power has the 6 dB between VV and VH that halving amplitude gives.
    np.testing.assert_allclose(first.chip.vv[:, 1:] / first.chip.vh[:, 1:], 4, rtol=1e-4)


def test_truncated_archive_is_an_error(shard: Path) -> None:
    with tarfile.open(shard, "a") as archive:
        archive.addfile(tarfile.TarInfo("a_4.vv.tif"))

    with pytest.raises(ValueError, match="incomplete"):
        list(read_shard(shard))


def test_yolo_dataset(shard: Path, tmp_path: Path) -> None:
    cv2 = pytest.importorskip("cv2")

    config = write_yolo_dataset({"train": [shard], "val": []}, tmp_path / "yolo")

    assert json.loads(config.read_text())["names"] == {"0": "ship"}
    image = cv2.imread(str(tmp_path / "yolo/images/train/a_1.png"))
    assert image.shape == (704, 704, 3) and (image[128:] == 114).all()
    label = (tmp_path / "yolo/labels/train/a_1.txt").read_text().split()
    np.testing.assert_allclose(np.array(label, float) * 704, [0, 43, 66, 6, 12], atol=0.01)
    assert (tmp_path / "yolo/labels/train/a_2.txt").read_text() == ""


def test_download_is_kept(fake_api: type[FakeApi], tmp_path: Path) -> None:
    api = fake_api(lambda *_: (200, b"tar"))

    paths = {download_shard("val", 3, tmp_path, api.http) for _ in range(2)}

    assert [path.name for path in paths] == ["val-000003.tar"]
    assert len(api.calls) == 1 and api.calls[0][1].endswith("/webdataset/val/val-000003.tar")
    with pytest.raises(ValueError, match="split"):
        download_shard("extra", 0, tmp_path, api.http)


class Scripted(Detector):
    kind = DetectorKind.CFAR

    def detect(self, chip: Chip) -> list[RawDetection]:
        return [
            RawDetection(60, 40, 72, 46, 0.9, 1, 1),
            RawDetection(61, 41, 70, 45, 0.6, 1, 1),  # The same ship again.
            RawDetection(5, 5, 9, 9, 0.3, 1, 1),
        ]


def test_score_counts_a_ship_once(shard: Path) -> None:
    scores = benchmark.score_detector(Scripted(), read_shard(shard), confidences=(0, 0.5, 0.95))

    assert [(s.ships, s.found, s.extra) for s in scores] == [(1, 1, 5), (1, 1, 3), (1, 0, 0)]
    assert (scores[1].recall, scores[1].precision) == (1, 0.25)


def test_benchmark_command(shard: Path, capsys: pytest.CaptureFixture[str]) -> None:
    benchmark.main(["--data", str(shard.parent), "--shard", "0"])

    out = capsys.readouterr().out
    assert "2 open-sea images, 1 labelled ships" in out and "100.0%" in out
