import zipfile
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import requests

from src.contracts import BoundingBox, TimeWindow
from src.ingestion.ais_client import ais_records
from src.ingestion.errors import (
    DataUnavailableError,
    ProviderRequestError,
    ProviderResponseError,
)
from src.ingestion.http import HttpClient
from src.ingestion.open_ais import DanishAISProvider, NoaaAISProvider, ship_type_name
from tests.conftest import FakeApi

# The header and the first row are copied from the archive's file for 10 June 2026.
DMA_HEADER = (
    "# Timestamp,Type of mobile,MMSI,Latitude,Longitude,Navigational status,ROT,SOG,COG,Heading,"
    "IMO,Callsign,Name,Ship type,Cargo type,Width,Length,Type of position fixing device,Draught,"
    "Destination,ETA,Data source type,A,B,C,D\n"
)
BALTIC = BoundingBox(west=12.0, south=55.0, east=13.0, north=56.0)
MIDNIGHT = datetime(2026, 6, 10, tzinfo=UTC)


def _dma_row(
    when: str,
    mmsi: str = "200000001",
    lat: float = 55.5,
    kind: str = "Class A",
    ship_type: str = "Undefined",
    length: str = "",
) -> str:
    return (
        f"{when},{kind},{mmsi},{lat},12.5,Engaged in fishing,,7.5,348.6,,Unknown,Unknown,,"
        f"{ship_type},,,{length},Undefined,,Unknown,,AIS,,,,\n"
    )


def _dma_zip(path: Path, *rows: str) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(path.stem + ".csv", DMA_HEADER + "".join(rows))


def _offline() -> HttpClient:
    return FakeApi(lambda *_: (404, {})).http


def _around(moment: datetime) -> TimeWindow:
    return TimeWindow.around(moment, timedelta(minutes=30), timedelta(minutes=30))


def test_danish_rows_are_normalised_across_midnight(tmp_path: Path) -> None:
    _dma_zip(
        tmp_path / "aisdk-2026-06-09.zip",
        _dma_row("09/06/2026 23:20:00"),  # too early
        _dma_row("09/06/2026 23:50:00"),
    )
    _dma_zip(
        tmp_path / "aisdk-2026-06-10.zip",
        _dma_row("10/06/2026 00:10:00", ship_type="Fishing", length="24"),
        _dma_row("10/06/2026 00:10:00", mmsi="200000002", lat=57.0),  # outside the box
        _dma_row("10/06/2026 00:10:00", mmsi="2190064", kind="Base Station"),
        _dma_row("10/06/2026 00:10:00", mmsi="992190001", kind="AtoN"),
    )
    provider = DanishAISProvider(tmp_path, http=_offline())
    records = ais_records(provider.fetch(BALTIC, _around(MIDNIGHT)))

    # Day and month are not swapped, and buoys and base stations are left out.
    assert [r.timestamp_utc for r in records] == [
        MIDNIGHT - timedelta(minutes=10),
        MIDNIGHT + timedelta(minutes=10),
    ]
    assert {r.mmsi for r in records} == {"200000001"}
    assert (records[0].sog_knots, records[0].cog_deg) == (7.5, 348.6)
    # The first ping came before the ship had sent its type and length.
    assert (records[0].vessel_type, records[0].vessel_length_m) == ("FISHING", 24)


def test_noaa_rows_are_normalised(tmp_path: Path) -> None:
    # Column names and the example row are from NOAA's 2025 data dictionary.
    row = {
        "mmsi": 477220100, "base_date_time": "2025-02-01T20:05:07", "longitude": -71.04182,
        "latitude": 42.35137, "sog": 5.6, "cog": 47.5, "heading": 45, "vessel_name": "X",
        "imo": "IMO0", "call_sign": "X", "vessel_type": 70, "status": 3, "length": 71,
        "width": 12, "draft": 3.5, "cargo": 70, "transceiver": "A",
    }  # fmt: skip
    pd.DataFrame([row]).to_csv(tmp_path / "ais-2025-02-01.csv.zst", index=False)
    boston = BoundingBox(west=-71.5, south=42.0, east=-70.5, north=42.7)
    moment = datetime(2025, 2, 1, 20, 5, 7, tzinfo=UTC)
    provider = NoaaAISProvider(tmp_path, http=_offline())
    [record] = ais_records(provider.fetch(boston, _around(moment)))
    assert (record.mmsi, record.timestamp_utc) == ("477220100", moment)
    assert (record.lat, record.lon) == (42.35137, -71.04182)
    assert (record.vessel_type, record.vessel_length_m) == ("CARGO", 71)


def test_file_addresses(tmp_path: Path) -> None:
    dma, noaa = DanishAISProvider(tmp_path), NoaaAISProvider(tmp_path)
    bucket = "https://s3.eu-central-1.amazonaws.com/aisdata.ais.dk"
    assert dma.url(date(2025, 2, 27)) == f"{bucket}/aisdk-2025-02-27.zip"
    assert dma.url(date(2025, 2, 26)) == f"{bucket}/2025/aisdk-2025-02-26.zip"
    assert noaa.url(date(2025, 1, 1)) == (
        "https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-2025-01-01.csv.zst"
    )
    with pytest.raises(DataUnavailableError):
        dma.url(date(2024, 2, 29))
    with pytest.raises(DataUnavailableError):
        noaa.url(date(2014, 12, 31))


def test_silence_that_proves_nothing_is_an_error(tmp_path: Path) -> None:
    galapagos = BoundingBox(west=-91, south=-1, east=-90, north=0)
    noon = _around(MIDNIGHT + timedelta(hours=12))
    provider = DanishAISProvider(tmp_path, http=_offline())
    with pytest.raises(DataUnavailableError, match="reception"):
        provider.fetch(galapagos, noon)
    with pytest.raises(DataUnavailableError, match="has not published 2026-06-10"):
        provider.fetch(BALTIC, noon)

    _dma_zip(tmp_path / "aisdk-2026-06-10.zip", _dma_row("10/06/2026 12:00:00", lat=57.5))
    with pytest.raises(DataUnavailableError, match="heard no ship"):
        provider.fetch(BALTIC, noon)


def test_quiet_window_in_a_covered_area_is_an_empty_table(tmp_path: Path) -> None:
    _dma_zip(tmp_path / "aisdk-2026-06-10.zip", _dma_row("10/06/2026 03:00:00"))
    provider = DanishAISProvider(tmp_path, http=_offline())
    assert provider.fetch(BALTIC, _around(MIDNIGHT + timedelta(hours=12))).empty


def test_a_hole_in_a_busy_archive_is_an_error(tmp_path: Path) -> None:
    """The US archive has one near Los Angeles on 25 March 2021. It made 56 honest ships ghosts."""
    minutes = [m for m in range(24 * 60) if not 11 * 60 + 45 <= m < 12 * 60 + 20]
    rows = [
        _dma_row(f"10/06/2026 {m // 60:02}:{m % 60:02}:{second:02}")
        for m in minutes
        for second in range(0, 60, 10)
    ]
    _dma_zip(tmp_path / "aisdk-2026-06-10.zip", *rows)
    provider = DanishAISProvider(tmp_path, http=_offline())

    with pytest.raises(DataUnavailableError, match="hole from 2026-06-10 11:44 to 12:20"):
        provider.fetch(BALTIC, _around(MIDNIGHT + timedelta(hours=12)))
    assert len(provider.fetch(BALTIC, _around(MIDNIGHT + timedelta(hours=9)))) > 100


@pytest.mark.parametrize("content", [b"not a zip", None])
def test_unreadable_files_are_reported(tmp_path: Path, content: bytes | None) -> None:
    path = tmp_path / "aisdk-2026-06-10.zip"
    if content is None:
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("a.csv", "some,other,columns\n1,2,3\n")
    else:
        path.write_bytes(content)
    with pytest.raises(ProviderResponseError, match="expected format"):
        DanishAISProvider(tmp_path, http=_offline()).fetch(
            BALTIC, _around(MIDNIGHT + timedelta(hours=12))
        )


@pytest.mark.parametrize(
    ("code", "name"), [(30, "FISHING"), (79.0, "CARGO"), (80, "TANKER"), (0, None), (None, None)]
)
def test_ship_type_names(code: Any, name: str | None) -> None:
    assert ship_type_name(code) == name


class _DroppingResponse(requests.Response):
    """Sends part of the body, then loses the connection."""

    def __init__(self, status: int, body: bytes, drop: bool) -> None:
        super().__init__()
        self.status_code = status
        self.body = body
        self.drop = drop

    def close(self) -> None:
        pass  # there is no socket behind this response

    def iter_content(self, chunk_size: int | None = 1, decode_unicode: bool = False) -> Any:
        yield self.body
        if self.drop:
            raise requests.exceptions.ChunkedEncodingError("connection lost")


def _download_api(replies: list[_DroppingResponse]) -> tuple[HttpClient, list[Any]]:
    ranges: list[Any] = []
    session = requests.Session()

    def request(method: str, url: str, **kwargs: Any) -> requests.Response:
        ranges.append(kwargs["headers"].get("Range"))
        return replies.pop(0)

    session.request = request  # type: ignore[method-assign,assignment]
    return HttpClient(session=session, sleep=lambda _: None, max_attempts=2), ranges


def test_download_resumes_where_it_stopped(tmp_path: Path) -> None:
    http, ranges = _download_api(
        [_DroppingResponse(200, b"abc", drop=True), _DroppingResponse(206, b"def", drop=False)]
    )
    http.download("https://example.test/f", tmp_path / "f")
    assert (tmp_path / "f").read_bytes() == b"abcdef"
    assert ranges == [None, "bytes=3-"]


def test_download_restarts_when_ranges_are_ignored_and_cleans_up(tmp_path: Path) -> None:
    http, _ = _download_api(
        [_DroppingResponse(200, b"abc", drop=True), _DroppingResponse(200, b"abcdef", drop=False)]
    )
    http.download("https://example.test/f", tmp_path / "f")
    assert (tmp_path / "f").read_bytes() == b"abcdef"

    http, _ = _download_api([_DroppingResponse(200, b"a", drop=True) for _ in range(2)])
    with pytest.raises(ProviderRequestError):
        http.download("https://example.test/g", tmp_path / "g")
    assert [p.name for p in tmp_path.iterdir()] == ["f"]
