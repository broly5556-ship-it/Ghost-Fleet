"""Shared fixtures. No test touches the network or needs credentials."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
import requests
from rasterio.transform import from_origin
from scipy.ndimage import gaussian_filter

from src.contracts import BoundingBox, OrbitDirection, SARScene
from src.geo import unproject_bounds
from src.ingestion.http import HttpClient
from src.ingestion.mock_provider import SyntheticDataset, generate_synthetic_dataset

Reply = tuple[int, Any] | tuple[int, Any, dict[str, str]] | Exception


class FakeSession(requests.Session):
    """Answers requests from a handler, so the real retry and parsing code runs."""

    def __init__(self, handler: Callable[[str, str, dict[str, Any]], Reply]) -> None:
        super().__init__()
        self.handler = handler
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    def request(self, method: str, url: str, **kwargs: Any) -> requests.Response:  # type: ignore[override]
        self.calls.append((method, url, kwargs))
        reply = self.handler(method, url, kwargs)
        if isinstance(reply, Exception):
            raise reply
        response = requests.Response()
        response.status_code = reply[0]
        response._content = (
            reply[1] if isinstance(reply[1], bytes) else json.dumps(reply[1]).encode()
        )
        response._content_consumed = True
        response.headers.update(reply[2] if len(reply) == 3 else {})
        return response


class FakeApi:
    def __init__(self, handler: Callable[[str, str, dict[str, Any]], Reply]) -> None:
        self.session = FakeSession(handler)
        self.waits: list[float] = []
        self.http = HttpClient(session=self.session, sleep=self.waits.append)

    @property
    def calls(self) -> list[tuple[str, str, dict[str, Any]]]:
        return self.session.calls


@pytest.fixture
def fake_api() -> type[FakeApi]:
    return FakeApi


@pytest.fixture
def aoi() -> BoundingBox:
    return BoundingBox(west=-92.3, south=-1.9, east=-92.1, north=-1.7)


@pytest.fixture(scope="session")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> SyntheticDataset:
    return generate_synthetic_dataset(tmp_path_factory.mktemp("synthetic"))


@dataclass(frozen=True)
class PaintedShip:
    """A bright bar in a test scene. Its centre is in pixels."""

    row: float
    col: float
    length_m: float = 120.0
    width_m: float = 20.0
    angle_deg: float = 0.0
    """0 points along the rows (north-south), 90 along the columns."""


PaintScene = Callable[..., SARScene]

_ORIGIN_X, _ORIGIN_Y, _CRS = 500_000.0, 5_900_000.0, "EPSG:32631"


@pytest.fixture
def paint_scene(tmp_path: Path) -> PaintScene:
    """Build a scene of speckled sea with ships exactly where a test wants them.

    By default it is 1152 pixels square: two by two chips of 640, sharing pixels 512 to 640.
    """

    def paint(
        ships: Sequence[PaintedShip],
        size: int = 1152,
        nodata_columns: int = 0,
        peak: float = 3.0,
    ) -> SARScene:
        rng = np.random.default_rng(1)
        ship_power = np.zeros((size, size))
        rows, cols = np.mgrid[:size, :size] + 0.5
        for ship in ships:
            angle = np.radians(ship.angle_deg)
            down, right = (rows - ship.row) * 10, (cols - ship.col) * 10
            along = np.abs(down * np.cos(angle) + right * np.sin(angle))
            across = np.abs(-down * np.sin(angle) + right * np.cos(angle))
            ship_power += (along <= ship.length_m / 2) & (across <= max(ship.width_m / 2, 5))
        ship_power = gaussian_filter(ship_power, 21 / 2.355 / 10) * peak
        vv = 0.02 * rng.gamma(4.4, 1 / 4.4, (size, size)) + ship_power
        vh = 0.004 * rng.gamma(4.4, 1 / 4.4, (size, size)) + ship_power / 5
        vv[:, :nodata_columns] = vh[:, :nodata_columns] = np.nan

        transform = from_origin(_ORIGIN_X, _ORIGIN_Y, 10, 10)
        path = tmp_path / "painted.tif"
        with rasterio.open(
            path, "w", driver="GTiff", dtype="float32", count=2, width=size, height=size,
            crs=_CRS, transform=transform, nodata=np.nan,
        ) as raster:  # fmt: skip
            raster.write(np.stack([vv, vh]).astype(np.float32))
        moment = datetime(2026, 6, 1, 6, tzinfo=UTC)
        bounds = (_ORIGIN_X, _ORIGIN_Y - size * 10, _ORIGIN_X + size * 10, _ORIGIN_Y)
        return SARScene(
            scene_id="PAINTED",
            source="test",
            acquisition_start_utc=moment,
            acquisition_end_utc=moment,
            orbit_direction=OrbitDirection.ASCENDING,
            crs=_CRS,
            transform=tuple(transform)[:6],
            width=size,
            height=size,
            pixel_size_x_m=10,
            pixel_size_y_m=10,
            bounds_wgs84=unproject_bounds(bounds, _CRS),
            valid_data_fraction=1 - nodata_columns / size,
            raster_path=path,
        )

    return paint
