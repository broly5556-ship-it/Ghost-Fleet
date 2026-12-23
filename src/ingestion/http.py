"""HTTP with retries for rate limits, server errors and dropped connections."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import requests
from requests.exceptions import ChunkedEncodingError

from src.ingestion.errors import ProviderRequestError, ProviderResponseError
from src.logging_setup import log_event

logger = logging.getLogger(__name__)


class HttpClient:
    """Thin ``requests`` wrapper with exponential backoff that honours ``Retry-After``."""

    def __init__(
        self,
        session: requests.Session | None = None,
        max_attempts: int = 5,
        backoff_s: float = 1.0,
        max_wait_s: float = 120.0,
        timeout_s: tuple[float, float] = (10.0, 180.0),
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self._session = session or requests.Session()
        self._max_attempts = max_attempts
        self._backoff_s = backoff_s
        self._max_wait_s = max_wait_s
        self._timeout_s = timeout_s
        self._sleep = sleep

    def request(self, method: str, url: str, **kwargs: Any) -> requests.Response:
        """Send a request and return the successful response, or raise ProviderRequestError."""
        for attempt in range(1, self._max_attempts + 1):
            status: int | None = None
            retry_after: float | None = None
            try:
                response = self._session.request(method, url, timeout=self._timeout_s, **kwargs)
            except (requests.ConnectionError, requests.Timeout) as error:
                problem = type(error).__name__
            else:
                if response.ok:
                    return response
                status = response.status_code
                problem = f"HTTP {status}: {response.text[:300]}"
                if status != 429 and status < 500:
                    raise ProviderRequestError(f"{method} {url} failed with {problem}", status)
                retry_after = _retry_after_seconds(response)

            wait = self._backoff_s * 2 ** (attempt - 1) if retry_after is None else retry_after
            if attempt == self._max_attempts or wait > self._max_wait_s:
                raise ProviderRequestError(
                    f"{method} {url} still failing after {attempt} attempt(s): {problem}", status
                )
            log_event(
                logger,
                logging.WARNING,
                "http_retry",
                url=url,
                status=status,
                attempt=attempt,
                wait_s=wait,
            )
            self._sleep(wait)
        raise AssertionError("unreachable")

    def download(self, url: str, path: Path) -> None:
        """Stream a large file to ``path``, resuming if the connection drops.

        ``path`` only appears once the file is complete.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        partial.unlink(missing_ok=True)
        for attempt in range(1, self._max_attempts + 1):
            done = partial.stat().st_size if partial.exists() else 0
            headers = {"Range": f"bytes={done}-"} if done else {}
            try:
                with (
                    self.request("GET", url, headers=headers, stream=True) as response,
                    # A server that ignores Range answers 200 with the whole file.
                    partial.open("ab" if response.status_code == 206 else "wb") as file,
                ):
                    for block in response.iter_content(1 << 20):
                        file.write(block)
            except (requests.ConnectionError, requests.Timeout, ChunkedEncodingError) as error:
                if attempt == self._max_attempts:
                    partial.unlink(missing_ok=True)
                    raise ProviderRequestError(
                        f"download of {url} kept failing: {error}"
                    ) from error
                wait = self._backoff_s * 2 ** (attempt - 1)
                log_event(
                    logger,
                    logging.WARNING,
                    "download_resumed",
                    url=url,
                    attempt=attempt,
                    wait_s=wait,
                )
                self._sleep(wait)
            else:
                os.replace(partial, path)
                return

    def request_json(self, method: str, url: str, **kwargs: Any) -> dict[str, Any]:
        """Like :meth:`request`, for endpoints that answer with a JSON object."""
        response = self.request(method, url, **kwargs)
        try:
            body = response.json()
        except requests.JSONDecodeError as error:
            raise ProviderResponseError(f"{url} did not return JSON") from error
        if not isinstance(body, dict):
            raise ProviderResponseError(f"{url} returned JSON that is not an object")
        return body


def _retry_after_seconds(response: requests.Response) -> float | None:
    value = response.headers.get("Retry-After")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        moment = parsedate_to_datetime(value)
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return max(0.0, (moment - datetime.now(UTC)).total_seconds())
