"""Settings, read only from the environment or a ``.env`` file."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, SecretStr

from src.ingestion.errors import MissingCredentialError


class Settings(BaseModel):
    """API credentials and endpoints. Secrets are masked when printed or logged."""

    model_config = ConfigDict(frozen=True)

    gfw_api_token: SecretStr | None = None
    gfw_base_url: str = "https://gateway.api.globalfishingwatch.org/v3"

    spire_api_token: SecretStr | None = None
    spire_graphql_url: str = "https://api.sml.kpler.com/graphql"

    sh_client_id: SecretStr | None = None
    sh_client_secret: SecretStr | None = None
    sh_base_url: str = "https://sh.dataspace.copernicus.eu"
    sh_token_url: str = (
        "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
    )

    @classmethod
    def from_env(cls, env_file: Path | None = Path(".env")) -> Settings:
        """Read settings. Real environment variables win over ``env_file``."""
        if env_file is not None:
            load_dotenv(env_file, override=False)
        found = {name: os.environ.get(name.upper(), "").strip() for name in cls.model_fields}
        return cls.model_validate({name: value for name, value in found.items() if value})

    def require(self, name: str) -> str:
        """Return a secret's value, or explain which variable is missing."""
        secret: SecretStr | None = getattr(self, name)
        if secret is None:
            raise MissingCredentialError(
                f"{name.upper()} is not set. Copy .env.example to .env and fill it in, "
                "or use the synthetic data, which needs no credentials."
            )
        return secret.get_secret_value()
