"""Tests for services.s3_utils."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from services import s3_utils


class FakeS3Client:
    """In-memory S3 mock implementing the subset of boto3 S3 methods used by s3_utils."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], dict] = {}
        self.presigned_calls: list[dict] = []

    def upload_file(self, filename: str, bucket: str, key: str, ExtraArgs=None) -> None:
        data = Path(filename).read_bytes()
        content_type = (ExtraArgs or {}).get("ContentType")
        self.objects[(bucket, key)] = {"Body": data, "ContentType": content_type}

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        obj = self.objects[(bucket, key)]
        Path(filename).write_bytes(obj["Body"])

    def head_object(self, Bucket: str, Key: str) -> dict:
        if (Bucket, Key) not in self.objects:
            raise s3_utils.ClientError(
                {
                    "Error": {"Code": "404", "Message": "Not Found"},
                    "ResponseMetadata": {"HTTPStatusCode": 404},
                },
                "HeadObject",
            )
        return {"ContentLength": len(self.objects[(Bucket, Key)]["Body"])}

    def put_object(self, Bucket: str, Key: str, Body: bytes, ContentType: str | None = None) -> None:
        self.objects[(Bucket, Key)] = {"Body": Body, "ContentType": ContentType}

    def get_object(self, Bucket: str, Key: str) -> dict:
        obj = self.objects[(Bucket, Key)]
        return {"Body": io.BytesIO(obj["Body"]), "ContentType": obj["ContentType"]}

    def get_paginator(self, name: str):
        assert name == "list_objects_v2"
        objects = self.objects

        class _Paginator:
            def paginate(self, Bucket: str, Prefix: str):
                contents = [
                    {"Key": k}
                    for (b, k) in sorted(objects.keys())
                    if b == Bucket and k.startswith(Prefix)
                ]
                yield {"Contents": contents}

        return _Paginator()

    def generate_presigned_url(self, ClientMethod: str, Params: dict, ExpiresIn: int) -> str:
        self.presigned_calls.append(
            {"method": ClientMethod, "params": Params, "expires_in": ExpiresIn}
        )
        return f"https://example.com/{Params['Bucket']}/{Params['Key']}?method={ClientMethod}&exp={ExpiresIn}"


def test_parse_and_build_s3_uri():
    assert s3_utils.parse_s3_uri("s3://andaaz-se/raw/vid_001/source.mp4") == (
        "andaaz-se",
        "raw/vid_001/source.mp4",
    )
    assert s3_utils.build_s3_uri("/artifacts/vid_001/status.json", bucket="my-bucket") == (
        "s3://my-bucket/artifacts/vid_001/status.json"
    )
    with pytest.raises(ValueError):
        s3_utils.parse_s3_uri("https://andaaz-se/key")
    with pytest.raises(ValueError):
        s3_utils.parse_s3_uri("s3://andaaz-se/")


def test_upload_download_and_exists(tmp_path: Path):
    client = FakeS3Client()
    src = tmp_path / "sample.mp4"
    src.write_bytes(b"video-bytes")

    uri = "s3://andaaz-se/raw/vid_123/source.mp4"
    assert not s3_utils.exists(uri, client=client)

    assert s3_utils.upload_file(src, uri, content_type="video/mp4", client=client) == uri
    assert s3_utils.exists(uri, client=client)
    assert client.objects[("andaaz-se", "raw/vid_123/source.mp4")]["ContentType"] == "video/mp4"

    dest = tmp_path / "nested" / "out.mp4"
    assert s3_utils.download_file(uri, dest, client=client) == str(dest)
    assert dest.read_bytes() == b"video-bytes"


def test_exists_reraises_non_404_client_error():
    class ForbiddenClient:
        def head_object(self, Bucket: str, Key: str):
            raise s3_utils.ClientError(
                {
                    "Error": {"Code": "403", "Message": "Forbidden"},
                    "ResponseMetadata": {"HTTPStatusCode": 403},
                },
                "HeadObject",
            )

    with pytest.raises(s3_utils.ClientError):
        s3_utils.exists("s3://andaaz-se/raw/vid_123/source.mp4", client=ForbiddenClient())


def test_write_and_read_json():
    client = FakeS3Client()
    uri = "s3://andaaz-se/artifacts/vid_123/manifest.json"
    payload = {"video_id": "vid_123", "chunks": [{"idx": 0}]}

    assert s3_utils.write_json(payload, uri, client=client) == uri
    assert client.objects[("andaaz-se", "artifacts/vid_123/manifest.json")]["ContentType"] == "application/json"
    assert s3_utils.read_json(uri, client=client) == payload


def test_presign_get_and_put():
    client = FakeS3Client()
    uri = "s3://andaaz-se/raw/vid_123/source.mp4"

    get_url = s3_utils.presign_get(uri, expires_s=120, client=client)
    put_url = s3_utils.presign_put(uri, content_type="video/mp4", expires_s=600, client=client)

    assert "method=get_object" in get_url
    assert "exp=120" in get_url
    assert "method=put_object" in put_url
    assert "exp=600" in put_url
    assert client.presigned_calls[1]["params"]["ContentType"] == "video/mp4"


def test_list_objects():
    client = FakeS3Client()
    client.put_object("andaaz-se", "frames/vid_1/burst/ev_1/t_00002000.jpg", b"2")
    client.put_object("andaaz-se", "frames/vid_1/burst/ev_1/t_00001000.jpg", b"1")
    client.put_object("andaaz-se", "frames/vid_1/coarse/t_00000000.jpg", b"0")

    uris = s3_utils.list_objects("s3://andaaz-se/frames/vid_1/burst/ev_1/", client=client)
    assert uris == [
        "s3://andaaz-se/frames/vid_1/burst/ev_1/t_00001000.jpg",
        "s3://andaaz-se/frames/vid_1/burst/ev_1/t_00002000.jpg",
    ]


def test_update_status_valid_and_invalid():
    client = FakeS3Client()
    for stage in s3_utils.VALID_STAGES:
        res = s3_utils.update_status(
            "vid_001",
            stage,
            detail={"step": stage},
            error="boom" if stage == "FAILED" else None,
            client=client,
        )
        assert res["video_id"] == "vid_001"
        assert res["stage"] == stage

    stored = json.loads(
        client.objects[("andaaz-se", "artifacts/vid_001/status.json")]["Body"].decode("utf-8")
    )
    assert stored["stage"] == "FAILED"
    assert stored["error"] == "boom"

    with pytest.raises(ValueError):
        s3_utils.update_status("vid_001", "UNKNOWN_STAGE", client=client)
