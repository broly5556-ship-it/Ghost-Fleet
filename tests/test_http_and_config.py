from pathlib import Path

import pytest
import requests

from src.config import Settings
from src.ingestion.errors import (
    MissingCredentialError,
    ProviderRequestError,
    ProviderResponseError,
)
from tests.conftest import FakeApi

URL = "https://example.test/api"


def _sequence(*replies):  # type: ignore[no-untyped-def]
    remaining = list(replies)
    return lambda *_: remaining.pop(0)


def test_retries_rate_limits_server_errors_and_dropped_connections() -> None:
    api = FakeApi(
        _sequence(
            (429, {}, {"Retry-After": "7"}),
            (503, {}),
            requests.ConnectionError("reset"),
            (200, {"ok": True}),
        )
    )
    assert api.http.request_json("GET", URL) == {"ok": True}
    assert api.waits == [7, 2, 4]


def test_retry_after_may_be_a_date() -> None:
    past = {"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}
    api = FakeApi(_sequence((429, {}, past), (200, {})))
    api.http.request("GET", URL)
    assert api.waits == [0]


def test_client_errors_are_not_retried() -> None:
    api = FakeApi(lambda *_: (403, {"error": "no access"}))
    with pytest.raises(ProviderRequestError, match="no access") as caught:
        api.http.request("GET", URL)
    assert caught.value.status_code == 403
    assert len(api.calls) == 1


def test_gives_up_after_the_last_attempt_or_an_unreasonable_wait() -> None:
    api = FakeApi(lambda *_: (500, {}))
    with pytest.raises(ProviderRequestError, match="after 5 attempt"):
        api.http.request("GET", URL)
    assert api.waits == [1, 2, 4, 8]

    api = FakeApi(lambda *_: (429, {}, {"Retry-After": "86400"}))
    with pytest.raises(ProviderRequestError):
        api.http.request("GET", URL)
    assert api.waits == []


def test_non_json_answers_are_reported() -> None:
    api = FakeApi(lambda *_: (200, b"<html>maintenance</html>"))
    with pytest.raises(ProviderResponseError):
        api.http.request_json("GET", URL)


def test_settings_come_from_env_file_and_stay_masked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in Settings.model_fields:
        # setenv first, so that monkeypatch also undoes what load_dotenv sets.
        monkeypatch.setenv(name.upper(), "")
        monkeypatch.delenv(name.upper())
    env_file = tmp_path / ".env"
    env_file.write_text("GFW_API_TOKEN=top-secret\nSH_CLIENT_ID=\n", encoding="utf-8")
    settings = Settings.from_env(env_file)

    assert settings.require("gfw_api_token") == "top-secret"
    assert "top-secret" not in repr(settings)
    with pytest.raises(MissingCredentialError, match="SH_CLIENT_ID"):
        settings.require("sh_client_id")
