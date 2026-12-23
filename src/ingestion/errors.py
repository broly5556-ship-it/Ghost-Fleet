"""Ingestion errors.

Providers raise instead of returning an empty result when they cannot answer. Downstream, "no
AIS here" means "ghost vessel", so an outage must never look like an empty sea.
"""


class IngestionError(Exception):
    """Base class for ingestion failures."""


class MissingCredentialError(IngestionError):
    """A required credential is not configured."""


class ProviderRequestError(IngestionError):
    """A provider refused the request, or stayed unavailable through every retry."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ProviderResponseError(IngestionError):
    """A provider answered with something this client cannot interpret safely."""


class DataUnavailableError(IngestionError):
    """The provider cannot have data for this time or area, so its silence means nothing."""
