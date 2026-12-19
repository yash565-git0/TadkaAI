"""Shared S3 storage, presigned URL, and pipeline status helpers for Andaaz Se."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import boto3
    from botocore.config import Config
    from botocore.exceptions import ClientError
except ImportError:  # pragma: no cover - allows importing in test/stub envs without boto3
    boto3 = None
    Config = None

    class ClientError(Exception):
        """Fallback ClientError when botocore is not installed."""

        def __init__(self, error_response: dict[str, Any], operation_name: str):
            self.response = error_response
            self.operation_name = operation_name
            super().__init__(f"{operation_name}: {error_response}")


DEFAULT_BUCKET = os.environ.get("S3_BUCKET", "andaaz-se")

VALID_STAGES = (
    "PENDING_UPLOAD",
    "INGESTING",
    "CHUNKING",
    "AUDIO_DONE",
    "COARSE_DONE",
    "READY",
    "TRANSCRIBING",
    "DISCOURSE",
    "STATE_DONE",
    "FAILED",
)

_NOT_FOUND_CODES = {"404", "NoSuchKey", "NotFound"}
_s3_client = None


def get_s3_client():
    """Return a cached boto3 S3 client configured with SigV4."""
    global _s3_client
    if _s3_client is None:
        if boto3 is None:
            raise ImportError(
                "boto3 is required for S3 operations. Install it with `pip install boto3`."
            )
        region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
        cfg = (
            Config(signature_version="s3v4", s3={"addressing_style": "virtual"})
            if Config is not None
            else None
        )
        endpoint_url = f"https://s3.{region}.amazonaws.com" if region else None
        _s3_client = boto3.client(
            "s3", region_name=region, endpoint_url=endpoint_url, config=cfg
        )
    return _s3_client


def parse_s3_uri(s3_uri: str) -> tuple[str, str]:
    """Parse an s3://bucket/key URI into (bucket, key)."""
    if not isinstance(s3_uri, str) or not s3_uri.startswith("s3://"):
        raise ValueError(f"Invalid S3 URI (expected s3://...): {s3_uri!r}")

    without_scheme = s3_uri[5:]
    bucket, _, key = without_scheme.partition("/")
    if not bucket or not key:
        raise ValueError(f"S3 URI must include both bucket and key: {s3_uri!r}")
    return bucket, key


def build_s3_uri(key: str, bucket: str | None = None) -> str:
    """Build an s3://bucket/key URI from a key and optional bucket name."""
    target_bucket = bucket or DEFAULT_BUCKET
    clean_key = key.lstrip("/")
    if not clean_key:
        raise ValueError("S3 key must not be empty.")
    return f"s3://{target_bucket}/{clean_key}"


def upload_file(
    local_path: str | Path,
    s3_uri: str,
    content_type: str | None = None,
    client: Any = None,
) -> str:
    """Upload a local file to S3 and return the destination S3 URI."""
    src = Path(local_path)
    if not src.is_file():
        raise FileNotFoundError(f"Local file not found for upload: {src}")

    bucket, key = parse_s3_uri(s3_uri)
    s3 = client or get_s3_client()
    extra_args = {"ContentType": content_type} if content_type else None

    if extra_args:
        s3.upload_file(str(src), bucket, key, ExtraArgs=extra_args)
    else:
        s3.upload_file(str(src), bucket, key)
    return s3_uri


def download_file(
    s3_uri: str,
    local_path: str | Path,
    client: Any = None,
) -> str:
    """Download an S3 object to local_path (creating parent directories) and return its path."""
    bucket, key = parse_s3_uri(s3_uri)
    dest = Path(local_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    s3 = client or get_s3_client()
    s3.download_file(bucket, key, str(dest))
    return str(dest)


def exists(s3_uri: str, client: Any = None) -> bool:
    """Check whether an S3 object exists via head_object."""
    bucket, key = parse_s3_uri(s3_uri)
    s3 = client or get_s3_client()
    try:
        s3.head_object(Bucket=bucket, Key=key)
        return True
    except ClientError as exc:
        err = exc.response.get("Error", {}) if hasattr(exc, "response") else {}
        status = str(
            exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode", "")
            if hasattr(exc, "response")
            else ""
        )
        code = str(err.get("Code", ""))
        if code in _NOT_FOUND_CODES or status == "404":
            return False
        raise


def list_objects(s3_prefix_uri: str, client: Any = None) -> list[str]:
    """List all S3 object URIs under a prefix in sorted order."""
    bucket, prefix = parse_s3_uri(s3_prefix_uri)
    s3 = client or get_s3_client()
    paginator = s3.get_paginator("list_objects_v2")
    uris: list[str] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            uris.append(f"s3://{bucket}/{obj['Key']}")
    return sorted(uris)


def write_json(data: Any, s3_uri: str, client: Any = None) -> str:
    """Serialize data as UTF-8 JSON and upload it to S3."""
    bucket, key = parse_s3_uri(s3_uri)
    s3 = client or get_s3_client()
    body = json.dumps(data, indent=2).encode("utf-8")
    s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=body,
        ContentType="application/json",
    )
    return s3_uri


def read_json(s3_uri: str, client: Any = None) -> Any:
    """Download an S3 JSON object and parse it."""
    bucket, key = parse_s3_uri(s3_uri)
    s3 = client or get_s3_client()
    resp = s3.get_object(Bucket=bucket, Key=key)
    raw = resp["Body"].read().decode("utf-8")
    return json.loads(raw)


def presign_get(
    s3_uri: str,
    expires_s: int = 3600,
    client: Any = None,
) -> str:
    """Generate a presigned GET URL for an S3 object."""
    bucket, key = parse_s3_uri(s3_uri)
    s3 = client or get_s3_client()
    return s3.generate_presigned_url(
        "get_object",
        Params={"Bucket": bucket, "Key": key},
        ExpiresIn=expires_s,
    )


def presign_put(
    s3_uri: str,
    content_type: str,
    expires_s: int = 900,
    client: Any = None,
) -> str:
    """Generate a presigned PUT URL for uploading an S3 object with a fixed Content-Type."""
    bucket, key = parse_s3_uri(s3_uri)
    s3 = client or get_s3_client()
    return s3.generate_presigned_url(
        "put_object",
        Params={"Bucket": bucket, "Key": key, "ContentType": content_type},
        ExpiresIn=expires_s,
    )


def update_status(
    video_id: str,
    stage: str,
    detail: Any = None,
    error: str | None = None,
    bucket: str | None = None,
    client: Any = None,
) -> dict[str, Any]:
    """Write artifacts/{video_id}/status.json to S3 and return the status payload."""
    if not video_id or not video_id.strip():
        raise ValueError("video_id must not be empty.")
    if stage not in VALID_STAGES:
        raise ValueError(f"Invalid stage {stage!r}; expected one of {VALID_STAGES}")

    payload: dict[str, Any] = {
        "video_id": video_id,
        "stage": stage,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "detail": detail,
        "error": error,
    }
    status_uri = build_s3_uri(f"artifacts/{video_id}/status.json", bucket=bucket)
    write_json(payload, status_uri, client=client)
    return payload
