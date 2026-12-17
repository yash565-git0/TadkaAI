"""AWS Lambda handler for POST /upload-url (M-01)."""

from __future__ import annotations

import base64
import json
from typing import Any
from uuid import uuid4

from services import s3_utils

ALLOWED_CONTENT_TYPES = {"video/mp4", "video/quicktime"}
ALLOWED_EXTENSIONS = (".mp4", ".mov")

CORS_HEADERS = {
    "Content-Type": "application/json",
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Headers": "Content-Type",
    "Access-Control-Allow-Methods": "POST,OPTIONS",
}


def _response(status_code: int, body: dict[str, Any]) -> dict[str, Any]:
    return {
        "statusCode": status_code,
        "headers": CORS_HEADERS,
        "body": json.dumps(body),
    }


def _parse_body(event: dict[str, Any]) -> dict[str, Any]:
    raw_body = event.get("body")
    if raw_body is None:
        return {}
    if isinstance(raw_body, dict):
        return raw_body
    if event.get("isBase64Encoded"):
        raw_body = base64.b64decode(raw_body).decode("utf-8")
    return json.loads(raw_body) if raw_body else {}


def create_upload_session(
    filename: str,
    content_type: str,
    bucket: str | None = None,
    client: Any = None,
) -> dict[str, Any]:
    """Validate upload metadata, initialize status.json, and return presigned PUT details."""
    if not filename or not filename.lower().endswith(ALLOWED_EXTENSIONS):
        raise ValueError(f"filename must end with one of {ALLOWED_EXTENSIONS}")
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise ValueError(
            f"Unsupported content_type {content_type!r}; expected one of {sorted(ALLOWED_CONTENT_TYPES)}"
        )

    video_id = f"vid_{uuid4().hex[:8]}"
    raw_s3_uri = s3_utils.build_s3_uri(f"raw/{video_id}/source.mp4", bucket=bucket)

    s3_utils.update_status(
        video_id=video_id,
        stage="PENDING_UPLOAD",
        detail={"filename": filename, "content_type": content_type},
        bucket=bucket,
        client=client,
    )
    upload_url = s3_utils.presign_put(
        raw_s3_uri,
        content_type=content_type,
        expires_s=900,
        client=client,
    )
    return {
        "video_id": video_id,
        "upload_url": upload_url,
        "raw_s3_uri": raw_s3_uri,
    }


def lambda_handler(event: dict[str, Any], context: Any = None, client: Any = None) -> dict[str, Any]:
    """Handle POST /upload-url API Gateway HTTP API requests."""
    try:
        payload = _parse_body(event or {})
    except (ValueError, json.JSONDecodeError) as exc:
        return _response(400, {"error": f"Invalid JSON request body: {exc}"})

    filename = str(payload.get("filename", "")).strip()
    content_type = str(payload.get("content_type", "")).strip()

    try:
        result = create_upload_session(
            filename=filename,
            content_type=content_type,
            client=client,
        )
    except ValueError as exc:
        return _response(400, {"error": str(exc)})

    return _response(200, result)
