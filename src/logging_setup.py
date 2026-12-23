"""Structured logging: one ``event key=value`` line per event, with UTC timestamps."""

from __future__ import annotations

import json
import logging
import time


def configure_logging(level: int = logging.INFO) -> None:
    """Install the log format. Call once, from an entry point only."""
    formatter = logging.Formatter(
        "%(asctime)sZ %(levelname)s %(name)s %(message)s", datefmt="%Y-%m-%dT%H:%M:%S"
    )
    formatter.converter = time.gmtime
    handler = logging.StreamHandler()
    handler.setFormatter(formatter)
    logging.basicConfig(level=level, handlers=[handler], force=True)


def log_event(logger: logging.Logger, level: int, event: str, **fields: object) -> None:
    """Log ``event`` with its fields in the order given, so runs can be compared by diff."""
    if logger.isEnabledFor(level):
        parts = [f"{key}={json.dumps(value, default=str)}" for key, value in fields.items()]
        logger.log(level, "%s", " ".join([event, *parts]))
