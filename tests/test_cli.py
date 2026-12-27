"""The commands as a user types them, with the web services replaced by stand-ins."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.io import MemoryFile
from rasterio.windows import from_bounds

from src.cli import main
from src.contracts import BoundingBox
from src.ingestion.mock_provider import SyntheticDataset
from src.ingestion.sar_client import SentinelHubProvider
from tests.conftest import FakeApi

PRODUCT = "S1A_IW_GRDH_1SDV_20260315T115204_20260315T115229_036113_043BC9_2981"
DAYS = ["--from", "2026-03-14", "--to", "2026-03-16"]


class Services:
    """Sentinel Hub, serving pieces of the practice scene, and AIS that is already on disk."""

    def __init__(self, dataset: SyntheticDataset, folder: Path) -> None:
        self.dataset = dataset
        self.data, self.out = folder / "data", folder / "results"
        self.products = [PRODUCT]
        self.downloads = 0
        bounds = dataset.scene.bounds_wgs84
        inside = BoundingBox(
            west=bounds.west + 0.002, south=bounds.south + 0.002,
            east=bounds.east - 0.002, north=bounds.north - 0.002,
        )  # fmt: skip
        self.areas = folder / "areas.json"
        land = str(dataset.land_path)
        area = {"bbox": inside.as_tuple(), "ais": "noaa", "coastline": [land]}
        self.areas.write_text(json.dumps({"practice": area}), encoding="utf-8")
        self.folders = ["--data", str(self.data), "--out", str(self.out)]
        self.where = [*self.folders, "--areas", str(self.areas), "--area", "practice"]

    def store_ais(self) -> None:
        cache = self.data / "ais" / "noaa"
        cache.mkdir(parents=True)
        for suffix in ("csv", "json"):
            shutil.copy(self.dataset.ais_path.with_suffix(f".{suffix}"), cache)

    def __call__(self, method: str, url: str, kwargs: dict[str, Any]) -> Any:
        if "openid-connect" in url:
            return 200, {"access_token": "t", "expires_in": 600}
        if url.endswith("/search"):
            orbit = {"sat:orbit_state": "descending"}
            return 200, {"features": [{"id": p, "properties": orbit} for p in self.products]}
        self.downloads += 1
        box = kwargs["json"]["input"]["bounds"]["bbox"]
        with rasterio.open(self.dataset.scene.raster_path) as raster:
            window = from_bounds(*box, raster.transform).round_offsets().round_lengths()
            power = raster.read(window=window, boundless=True, fill_value=0)
        with MemoryFile() as memory:
            with memory.open(driver="GTiff", width=power.shape[2], height=power.shape[1],
                             count=3, dtype="float32") as target:  # fmt: skip
                target.write(np.concatenate([power, (power[:1] > 0).astype(np.float32)]))
            return 200, bytes(memory.read())


@pytest.fixture
def services(
    dataset: SyntheticDataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Services:
    fake = Services(dataset, tmp_path)

    def connect(_: Any, output_dir: Path) -> SentinelHubProvider:
        return SentinelHubProvider("id", "secret", output_dir, http=FakeApi(fake).http)

    monkeypatch.setattr(SentinelHubProvider, "from_settings", connect)
    monkeypatch.chdir(tmp_path)  # so that no .env of the developer is read
    return fake


def _verdicts(folder: Path) -> pd.Series[int]:
    [table] = folder.glob("*/ships.csv")
    return pd.read_csv(table)["category"].value_counts()


def test_demo(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[str] = []
    monkeypatch.setattr("webbrowser.open", opened.append)

    code = main(["demo", "--data", str(tmp_path / "d"), "--out", str(tmp_path / "r"), "--open"])

    printed = capsys.readouterr().out
    assert code == 0
    assert "11 of 11 ships judged correctly" in printed
    assert "4 suspected ghosts" in printed
    assert opened == [(tmp_path / "r" / "synthetic" / "map.html").resolve().as_uri()]


def test_run_from_download_to_map(services: Services, capsys: pytest.CaptureFixture[str]) -> None:
    services.store_ais()

    assert main(["run", *services.where, *DAYS]) == 0

    counts = _verdicts(services.out)
    assert counts["MATCHED_LEGAL"] == 7
    assert counts["SUSPECTED_GHOST"] == 3
    assert counts["DARK_EVENT_CORROBORATED"] == 1
    [folder] = services.out.iterdir()
    assert folder.name.startswith(PRODUCT)
    assert (folder / "map.html").is_file()
    assert "1 radar image(s)" in capsys.readouterr().out


def test_single_steps_give_the_same_result_as_run(services: Services) -> None:
    services.store_ais()
    assert main(["run", *services.where, *DAYS]) == 0
    [together] = services.out.iterdir()
    files = {path.name: path.read_bytes() for path in together.iterdir()}
    shutil.rmtree(services.out)

    scenes = str(services.data / "scenes")
    assert main(["ingest", *services.where, *DAYS]) == 0
    assert main(["detect", scenes, *services.where]) == 0
    assert main(["match", scenes, *services.where]) == 0

    assert services.downloads == 1  # the second time the image came from disk
    for name, content in files.items():
        if name != "map.html":  # Folium gives its elements random names
            assert (together / name).read_bytes() == content, name


def test_without_ais_nobody_is_accused(
    services: Services, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GFW_API_TOKEN", raising=False)

    assert main(["run", *services.where, *DAYS, "--ais", "gfw"]) == 1

    assert "skipped, no AIS. GFW_API_TOKEN is not set" in capsys.readouterr().err
    assert not list(services.out.glob("*/ghosts.geojson"))
    assert not list(services.out.glob("*/map.html"))


def test_minimum_confidence(services: Services) -> None:
    services.store_ais()

    assert main(["run", *services.where, *DAYS, "--min-confidence", "1"]) == 0

    counts = _verdicts(services.out)
    assert "SUSPECTED_GHOST" not in counts
    assert counts["MATCHED_LEGAL"] == 7


def test_no_radar_image_in_that_period(
    services: Services, capsys: pytest.CaptureFixture[str]
) -> None:
    services.products = []

    assert main(["run", *services.where, *DAYS]) == 1
    assert "did not image this area" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["run", "--area", "atlantis", *DAYS], "Choose from: galapagos"),
        (["run", "--ais", "noaa", *DAYS], "--area or --bbox"),
        (["run", "--bbox", "11", "56", "12", "57", *DAYS], "--ais"),
        (["run", "--bbox", "12", "56", "11", "57", "--ais", "dma", *DAYS], "west must be less"),
        (["run", "--area", "kattegat", "--from", "2026-03-14", "--to", "2026-03-01"], "before"),
        (["run", "--area", "kattegat", *DAYS, "--lookback", "-1"], "--lookback"),
        (["run", "--area", "kattegat", *DAYS, "--min-confidence", "90"], "between 0 and 1"),
        (["run", "--area", "kattegat", *DAYS, "--mpa", "gone.geojson"], "no file gone.geojson"),
        (["run", "--area", "kattegat", *DAYS, "--detector", "yolo"], "no YOLO weights"),
        (["detect", "nothing.scene.json"], "nothing.scene.json"),
        (["detect", "."], "not a .scene.json file"),
    ],
)
def test_mistakes_are_explained_in_one_line(
    services: Services, capsys: pytest.CaptureFixture[str], extra: list[str], message: str
) -> None:
    assert main([*extra, *services.folders]) == 1

    error = capsys.readouterr().err
    assert error.startswith("error: ")
    assert message in error
    assert services.downloads == 0


def test_missing_keys_are_explained(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    for name in ("SH_CLIENT_ID", "SH_CLIENT_SECRET"):
        monkeypatch.delenv(name, raising=False)

    assert main(["run", "--area", "kattegat", *DAYS]) == 1
    assert "SH_CLIENT_ID is not set" in capsys.readouterr().err


def test_dates_must_be_dates() -> None:
    with pytest.raises(SystemExit):
        main(["run", "--area", "kattegat", "--from", "yesterday"])
