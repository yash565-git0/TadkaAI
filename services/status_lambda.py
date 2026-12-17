"""AWS Lambda handler for GET /status?video_id=... (M-01)."""

from __future__ import annotations

import json
from typing import Any

from services import s3_utils

CORS_HEADERS = {
    "Content-Type": "application/json",
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Headers": "Content-Type",
    "Access-Control-Allow-Methods": "GET,OPTIONS",
}


def _response(status_code: int, body: dict[str, Any]) -> dict[str, Any]:
    return {
        "statusCode": status_code,
        "headers": CORS_HEADERS,
        "body": json.dumps(body),
    }


def get_video_status(
    video_id: str,
    bucket: str | None = None,
    client: Any = None,
) -> dict[str, Any] | None:
    """Fetch status.json for video_id and attach a presigned manifest_url when READY."""
    status_uri = s3_utils.build_s3_uri(f"artifacts/{video_id}/status.json", bucket=bucket)
    if not s3_utils.exists(status_uri, client=client):
        return None

    status_data = s3_utils.read_json(status_uri, client=client)
    if status_data.get("stage") == "READY":
        manifest_uri = s3_utils.build_s3_uri(
            f"artifacts/{video_id}/manifest.json", bucket=bucket
        )
        status_data["manifest_s3_uri"] = manifest_uri
        status_data["manifest_url"] = s3_utils.presign_get(
            manifest_uri, expires_s=3600, client=client
        )
    return status_data


def lambda_handler(event: dict[str, Any], context: Any = None, client: Any = None) -> dict[str, Any]:
    """Handle GET /status?video_id=... API Gateway HTTP API requests."""
    params = (event or {}).get("queryStringParameters") or {}
    video_id = str(params.get("video_id", "")).strip()
    if not video_id:
        return _response(400, {"error": "Missing required query parameter: video_id"})

    status_data = get_video_status(video_id=video_id, client=client)
    if status_data is None:
        return _response(404, {"error": f"No status found for video_id={video_id!r}"})

    return _response(200, status_data)
