"""SAR providers, the Sentinel Hub client, and the on-disk scene format.

A scene on disk is a GeoTIFF plus a ``<name>.scene.json`` file holding its ``SARScene``. The
raster path inside the JSON is relative, so a scene folder can be moved between machines.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from rasterio.windows import Window

from src.config import Settings
from src.contracts import BoundingBox, OrbitDirection, SARScene, TimeWindow
from src.geo import project_bounds, unproject_bounds, utm_crs
from src.ingestion.errors import (
    DataUnavailableError,
    IngestionError,
    ProviderRequestError,
    ProviderResponseError,
)
from src.ingestion.http import HttpClient
from src.logging_setup import log_event

logger = logging.getLogger(__name__)

SCENE_SUFFIX = ".scene.json"


def save_scene_metadata(scene: SARScene) -> Path:
    """Write the scene's JSON next to its raster and return the JSON path."""
    path = scene.raster_path.with_suffix(SCENE_SUFFIX)
    portable = scene.model_copy(update={"raster_path": Path(scene.raster_path.name)})
    partial = path.with_name(path.name + ".part")
    partial.write_text(portable.model_dump_json(indent=2), encoding="utf-8")
    os.replace(partial, path)
    return path


def load_scene(path: Path) -> SARScene:
    """Read a ``.scene.json`` file. The returned raster path is usable as is."""
    scene = SARScene.model_validate_json(path.read_text(encoding="utf-8"))
    raster = path.parent / scene.raster_path
    if not raster.is_file():
        raise IngestionError(f"{path} refers to a missing raster: {raster}")
    return scene.model_copy(update={"raster_path": raster})


class SARProvider(ABC):
    """Source of SAR scenes."""

    name: str

    @abstractmethod
    def fetch_scenes(
        self, aoi: BoundingBox, window: TimeWindow, orbit: OrbitDirection | None = None
    ) -> list[SARScene]:
        """Scenes that overlap ``aoi`` and were acquired in ``window``, oldest first.

        An empty list means the satellite did not image the area.
        """


@dataclass(frozen=True)
class Sentinel1Product:
    """Catalogue entry for one Sentinel-1 GRD product."""

    product_id: str
    platform: str
    start: datetime
    end: datetime
    orbit: OrbitDirection


_PRODUCT_ID = re.compile(r"^(S1[A-Z])_IW_GRD[FHM]_1SDV_(\d{8}T\d{6})_(\d{8}T\d{6})_")


def parse_product(feature: dict[str, Any]) -> Sentinel1Product:
    """Read a catalogue feature.

    Start and end times come from the product ID, because the catalogue's ``datetime`` property
    holds a single instant.
    """
    product_id = str(feature.get("id", ""))
    match = _PRODUCT_ID.match(product_id)
    if match is None:
        raise ProviderResponseError(f"not a Sentinel-1 IW dual-pol VV+VH GRD product: {product_id}")
    orbit = str((feature.get("properties") or {}).get("sat:orbit_state", "")).upper()
    if orbit not in set(OrbitDirection):
        raise ProviderResponseError(f"{product_id} has no usable sat:orbit_state")
    start, end = (
        datetime.strptime(text, "%Y%m%dT%H%M%S").replace(tzinfo=UTC) for text in match.groups()[1:]
    )
    return Sentinel1Product(product_id, match.group(1), start, end, OrbitDirection(orbit))


@dataclass(frozen=True)
class RasterGrid:
    """North-up pixel grid in a metric CRS."""

    crs: str
    min_x: float
    max_y: float
    resolution_m: float
    width: int
    height: int

    @classmethod
    def covering(cls, bbox: BoundingBox, resolution_m: float) -> RasterGrid:
        """Grid in the box's UTM zone, snapped outwards to whole pixels."""
        crs = utm_crs(*bbox.centroid)
        min_x, min_y, max_x, max_y = project_bounds(bbox, crs)
        left, bottom = math.floor(min_x / resolution_m), math.floor(min_y / resolution_m)
        right, top = math.ceil(max_x / resolution_m), math.ceil(max_y / resolution_m)
        return cls(
            crs, left * resolution_m, top * resolution_m, resolution_m, right - left, top - bottom
        )

    def bounds(self, window: Window | None = None) -> tuple[float, float, float, float]:
        """``(min_x, min_y, max_x, max_y)`` of a pixel window, or of the whole grid."""
        w = window or Window(0, 0, self.width, self.height)
        min_x = self.min_x + w.col_off * self.resolution_m
        max_y = self.max_y - w.row_off * self.resolution_m
        return (
            min_x,
            max_y - w.height * self.resolution_m,
            min_x + w.width * self.resolution_m,
            max_y,
        )

    def windows(self, size: int) -> Iterator[Window]:
        """Non-overlapping windows of at most ``size`` pixels a side that cover the grid."""
        for row in range(0, self.height, size):
            for col in range(0, self.width, size):
                yield Window(col, row, min(size, self.width - col), min(size, self.height - row))


_EVALSCRIPT = """//VERSION=3
function setup() {
  return {
    input: [{ bands: ["VV", "VH", "dataMask"], units: ["LINEAR_POWER", "LINEAR_POWER", "DN"] }],
    output: { id: "default", bands: 3, sampleType: "FLOAT32" }
  };
}
function evaluatePixel(sample) {
  return [sample.VV, sample.VH, sample.dataMask];
}
"""


class SentinelHubProvider(SARProvider):
    """Sentinel-1 GRD (IW, VV+VH) from Sentinel Hub on the Copernicus Data Space Ecosystem.

    Scenes are stored as linear sigma0 without speckle filtering, which would blur away small
    boats. Areas over the 2500 x 2500 pixel request limit are downloaded in blocks. Scenes
    already in ``output_dir`` are reused, so repeating a run costs no quota.
    """

    name = "sentinel-hub"

    MAX_REQUEST_PIXELS = 2500

    def __init__(
        self,
        client_id: str,
        client_secret: str,
        output_dir: Path,
        base_url: str = "https://sh.dataspace.copernicus.eu",
        token_url: str = (
            "https://identity.dataspace.copernicus.eu"
            "/auth/realms/CDSE/protocol/openid-connect/token"
        ),
        http: HttpClient | None = None,
        resolution_m: float = 10.0,
        max_blocks: int = 64,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client_id = client_id
        self._client_secret = client_secret
        self._output_dir = output_dir
        self._base_url = base_url.rstrip("/")
        self._token_url = token_url
        self._http = http or HttpClient()
        self._resolution_m = resolution_m
        self._max_blocks = max_blocks
        self._clock = clock
        self._token = ""
        self._token_expires = -math.inf

    @classmethod
    def from_settings(cls, settings: Settings, output_dir: Path) -> SentinelHubProvider:
        return cls(
            settings.require("sh_client_id"),
            settings.require("sh_client_secret"),
            output_dir,
            settings.sh_base_url,
            settings.sh_token_url,
        )

    def fetch_scenes(
        self, aoi: BoundingBox, window: TimeWindow, orbit: OrbitDirection | None = None
    ) -> list[SARScene]:
        scenes = []
        for product in self.search(aoi, window, orbit):
            try:
                scenes.append(self.download(product, aoi))
            except DataUnavailableError as error:
                # Catalogue footprints are approximate, so a product can miss a small AOI.
                log_event(logger, logging.WARNING, "sar_scene_empty", detail=str(error))
        return scenes

    def search(
        self, aoi: BoundingBox, window: TimeWindow, orbit: OrbitDirection | None = None
    ) -> list[Sentinel1Product]:
        """List matching products without downloading imagery."""
        conditions = ["sar:instrument_mode='IW'", "s1:polarization='DV'"]
        if orbit is not None:
            conditions.append(f"sat:orbit_state='{orbit.value.lower()}'")
        payload: dict[str, Any] = {
            "collections": ["sentinel-1-grd"],
            "bbox": list(aoi.as_tuple()),
            "datetime": f"{_iso(window.start)}/{_iso(window.end)}",
            "filter": " AND ".join(conditions),
            "filter-lang": "cql2-text",
            "limit": 100,
        }
        products: dict[tuple[str, datetime], Sentinel1Product] = {}
        while True:
            body = self._authorized("POST", "/catalog/v1/search", json=payload).json()
            if not isinstance(body.get("features"), list):
                raise ProviderResponseError("catalogue response has no 'features' list")
            for feature in body["features"]:
                product = parse_product(feature)
                # The same acquisition can be listed twice, for example after reprocessing.
                products[(product.platform, product.start)] = product
            token = (body.get("context") or {}).get("next")
            if token is None:
                break
            if token == payload.get("next"):
                raise ProviderResponseError("catalogue pagination did not advance")
            payload["next"] = token
        found = sorted(products.values(), key=lambda p: (p.start, p.product_id))
        log_event(logger, logging.INFO, "sar_products_found", count=len(found))
        return found

    def download(self, product: Sentinel1Product, aoi: BoundingBox) -> SARScene:
        """Download one product, cropped to ``aoi``, or reuse the copy already on disk."""
        grid = RasterGrid.covering(aoi, self._resolution_m)
        windows = list(grid.windows(self.MAX_REQUEST_PIXELS))
        if len(windows) > self._max_blocks:
            raise ValueError(
                f"the area needs {len(windows)} requests of up to {self.MAX_REQUEST_PIXELS} px a "
                f"side, over the limit of {self._max_blocks}. Use a smaller area, a coarser "
                "resolution_m, or raise max_blocks."
            )
        digest = hashlib.sha256(repr(grid).encode()).hexdigest()[:10]
        raster = self._output_dir / f"{product.product_id}_{digest}.tif"
        metadata = raster.with_suffix(SCENE_SUFFIX)
        if metadata.is_file() and raster.is_file():
            log_event(logger, logging.INFO, "sar_scene_reused", scene=product.product_id)
            return load_scene(metadata)

        self._output_dir.mkdir(parents=True, exist_ok=True)
        partial = raster.with_name(raster.name + ".part")
        transform = from_origin(grid.min_x, grid.max_y, grid.resolution_m, grid.resolution_m)
        valid_pixels = 0
        try:
            with rasterio.open(
                partial,
                "w",
                driver="GTiff",
                width=grid.width,
                height=grid.height,
                count=2,
                dtype="float32",
                crs=grid.crs,
                transform=transform,
                nodata=math.nan,
                compress="deflate",
                tiled=True,
                BIGTIFF="IF_SAFER",
            ) as target:
                target.descriptions = ("VV", "VH")
                for number, window in enumerate(windows, start=1):
                    block, valid = self._block(product, grid, window)
                    target.write(block, window=window)
                    valid_pixels += valid
                    log_event(logger, logging.INFO, "sar_block_done", block=number, of=len(windows))
            if valid_pixels == 0:
                raise DataUnavailableError(f"{product.product_id} has no data inside the AOI")
            os.replace(partial, raster)
        finally:
            partial.unlink(missing_ok=True)

        scene = SARScene(
            scene_id=product.product_id,
            source=self.name,
            platform=product.platform,
            acquisition_start_utc=product.start,
            acquisition_end_utc=product.end,
            orbit_direction=product.orbit,
            crs=grid.crs,
            transform=tuple(transform)[:6],
            width=grid.width,
            height=grid.height,
            pixel_size_x_m=grid.resolution_m,
            pixel_size_y_m=grid.resolution_m,
            bounds_wgs84=unproject_bounds(grid.bounds(), grid.crs),
            valid_data_fraction=valid_pixels / (grid.width * grid.height),
            raster_path=raster,
        )
        save_scene_metadata(scene)
        return scene

    def _block(
        self, product: Sentinel1Product, grid: RasterGrid, window: Window
    ) -> tuple[np.ndarray[Any, np.dtype[np.float32]], int]:
        """Fetch one block as ``(VV+VH array with NaN for no data, valid pixel count)``."""
        epsg = grid.crs.removeprefix("EPSG:")
        body = {
            "input": {
                "bounds": {
                    "bbox": list(grid.bounds(window)),
                    "properties": {"crs": f"http://www.opengis.net/def/crs/EPSG/0/{epsg}"},
                },
                "data": [
                    {
                        "type": "sentinel-1-grd",
                        "dataFilter": {
                            # Exactly this pass, so t_SAR stays true for every pixel.
                            "timeRange": {
                                "from": _iso(product.start - timedelta(seconds=1)),
                                "to": _iso(product.end),
                            },
                            "acquisitionMode": "IW",
                            "polarization": "DV",
                            "resolution": "HIGH",
                            "orbitDirection": product.orbit.value,
                        },
                        "processing": {
                            "backCoeff": "SIGMA0_ELLIPSOID",
                            "orthorectify": True,
                            "demInstance": "COPERNICUS_30",
                            "speckleFilter": {"type": "NONE"},
                        },
                    }
                ],
            },
            "output": {
                "width": window.width,
                "height": window.height,
                "responses": [{"identifier": "default", "format": {"type": "image/tiff"}}],
            },
            "evalscript": _EVALSCRIPT,
        }
        response = self._authorized(
            "POST", "/process/v1", json=body, headers={"Accept": "image/tiff"}
        )
        try:
            with MemoryFile(response.content) as memory, memory.open() as source:
                data = source.read().astype(np.float32)
        except rasterio.errors.RasterioError as error:
            raise ProviderResponseError("Process API did not return a readable GeoTIFF") from error
        if data.shape != (3, window.height, window.width):
            raise ProviderResponseError(f"Process API returned an unexpected shape: {data.shape}")
        valid = data[2] > 0
        return np.where(valid, data[:2], np.float32(np.nan)), int(valid.sum())

    def _authorized(self, method: str, path: str, **kwargs: Any) -> Any:
        """Send an authenticated request, renewing the token once if it is rejected."""
        headers = kwargs.pop("headers", {})
        for attempt in (1, 2):
            if self._clock() >= self._token_expires:
                self._renew_token()
            auth = {"Authorization": f"Bearer {self._token}", **headers}
            try:
                return self._http.request(method, f"{self._base_url}{path}", headers=auth, **kwargs)
            except ProviderRequestError as error:
                if error.status_code != 401 or attempt == 2:
                    raise
                self._token_expires = -math.inf
        raise AssertionError("unreachable")

    def _renew_token(self) -> None:
        body = self._http.request_json(
            "POST",
            self._token_url,
            data={
                "grant_type": "client_credentials",
                "client_id": self._client_id,
                "client_secret": self._client_secret,
            },
        )
        if not body.get("access_token"):
            raise ProviderResponseError("token endpoint returned no access_token")
        self._token = str(body["access_token"])
        # Renew a minute early so a token cannot expire in the middle of a request.
        self._token_expires = self._clock() + float(body.get("expires_in", 600)) - 60


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
