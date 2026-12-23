"""Shared fixtures. No test touches the network or needs credentials."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest
import requests

from src.contracts import BoundingBox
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
