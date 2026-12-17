"""Structured JSON logging helper for CloudWatch Logs (1A.10)."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any


def get_logger(name: str = "andaaz_se") -> logging.Logger:
    """Return a logger configured to emit single-line JSON to stdout."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def log_stage(
    logger: logging.Logger,
    video_id: str,
    stage: str,
    elapsed_ms: int | float | None = None,
    file_size_mb: float | None = None,
    frame_count: int | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Emit a structured JSON log record for a pipeline stage."""
    record: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "video_id": video_id,
        "stage": stage,
    }
    if elapsed_ms is not None:
        record["elapsed_ms"] = int(round(elapsed_ms))
    if file_size_mb is not None:
        record["file_size_mb"] = round(file_size_mb, 3)
    if frame_count is not None:
        record["frame_count"] = frame_count
    record.update({k: v for k, v in extra.items() if v is not None})

    logger.info(json.dumps(record))
    return record
