"""Tests for upload_lambda, status_lambda, and mocks/manifest.json."""

from __future__ import annotations

import json
from pathlib import Path

from services import s3_utils, status_lambda, upload_lambda


class _MockS3:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], dict] = {}

    def head_object(self, Bucket: str, Key: str) -> dict:
        if (Bucket, Key) not in self.objects:
            raise s3_utils.ClientError(
                {
                    "Error": {"Code": "404"},
                    "ResponseMetadata": {"HTTPStatusCode": 404},
                },
                "HeadObject",
            )
        return {}

    def put_object(self, Bucket: str, Key: str, Body: bytes, ContentType: str | None = None) -> None:
        self.objects[(Bucket, Key)] = {"Body": Body, "ContentType": ContentType}

    def get_object(self, Bucket: str, Key: str) -> dict:
        import io

        return {"Body": io.BytesIO(self.objects[(Bucket, Key)]["Body"])}

    def generate_presigned_url(self, ClientMethod: str, Params: dict, ExpiresIn: int) -> str:
        return f"https://s3.mock/{Params['Bucket']}/{Params['Key']}?op={ClientMethod}&exp={ExpiresIn}"


def test_upload_lambda_success_and_validation():
    client = _MockS3()

    bad = upload_lambda.lambda_handler(
        {"body": json.dumps({"filename": "notes.txt", "content_type": "text/plain"})},
        client=client,
    )
    assert bad["statusCode"] == 400

    ok = upload_lambda.lambda_handler(
        {"body": json.dumps({"filename": "tadka.mp4", "content_type": "video/mp4"})},
        client=client,
    )
    assert ok["statusCode"] == 200
    body = json.loads(ok["body"])
    assert body["video_id"].startswith("vid_")
    assert body["raw_s3_uri"] == f"s3://andaaz-se/raw/{body['video_id']}/source.mp4"
    assert "op=put_object" in body["upload_url"]

    status_key = ("andaaz-se", f"artifacts/{body['video_id']}/status.json")
    assert status_key in client.objects
    stored = json.loads(client.objects[status_key]["Body"].decode("utf-8"))
    assert stored["stage"] == "PENDING_UPLOAD"


def test_status_lambda_lifecycle():
    client = _MockS3()

    missing_param = status_lambda.lambda_handler({"queryStringParameters": {}}, client=client)
    assert missing_param["statusCode"] == 400

    not_found = status_lambda.lambda_handler(
        {"queryStringParameters": {"video_id": "vid_nope"}}, client=client
    )
    assert not_found["statusCode"] == 404

    s3_utils.update_status("vid_100", "INGESTING", client=client)
    res_ingesting = status_lambda.lambda_handler(
        {"queryStringParameters": {"video_id": "vid_100"}}, client=client
    )
    assert res_ingesting["statusCode"] == 200
    body_ing = json.loads(res_ingesting["body"])
    assert body_ing["stage"] == "INGESTING"
    assert "manifest_url" not in body_ing

    s3_utils.update_status("vid_100", "READY", client=client)
    res_ready = status_lambda.lambda_handler(
        {"queryStringParameters": {"video_id": "vid_100"}}, client=client
    )
    assert res_ready["statusCode"] == 200
    body_ready = json.loads(res_ready["body"])
    assert body_ready["stage"] == "READY"
    assert "op=get_object" in body_ready["manifest_url"]
    assert body_ready["manifest_s3_uri"] == "s3://andaaz-se/artifacts/vid_100/manifest.json"


def test_mocks_manifest_schema():
    manifest_path = Path(__file__).resolve().parents[2] / "mocks" / "manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key in ("video_id", "sha256", "duration_ms", "chunks", "scene_cuts_ms", "coarse_frames"):
        assert key in data
    assert isinstance(data["chunks"], list) and len(data["chunks"]) > 0
    assert isinstance(data["coarse_frames"], list) and len(data["coarse_frames"]) > 0
