"""Tests for worker.py and clip_service.py using a stub media_core and in-memory S3."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from services import clip_service, s3_utils, worker


class _MockS3:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], dict] = {}
        self.download_count = 0

    def upload_file(self, filename: str, bucket: str, key: str, ExtraArgs=None) -> None:
        self.objects[(bucket, key)] = {
            "Body": Path(filename).read_bytes(),
            "ContentType": (ExtraArgs or {}).get("ContentType"),
        }

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        self.download_count += 1
        Path(filename).write_bytes(self.objects[(bucket, key)]["Body"])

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
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)]["Body"])}

    def get_paginator(self, name: str):
        objects = self.objects

        class _Paginator:
            def paginate(self, Bucket: str, Prefix: str):
                yield {
                    "Contents": [
                        {"Key": k}
                        for (b, k) in sorted(objects.keys())
                        if b == Bucket and k.startswith(Prefix)
                    ]
                }

        return _Paginator()

    def generate_presigned_url(self, ClientMethod: str, Params: dict, ExpiresIn: int) -> str:
        return f"https://s3.mock/{Params['Bucket']}/{Params['Key']}?op={ClientMethod}&exp={ExpiresIn}"


class _StubMediaCore:
    def probe_video(self, video_path: str) -> dict:
        return {
            "duration_ms": 90_000,
            "fps": 30.0,
            "width": 1280,
            "height": 720,
            "sha256": "deadbeef" * 8,
        }

    def chunk_video(self, video_path: str, out_dir: str, **kwargs) -> list[dict]:
        return [{"idx": 0, "start_ms": 0, "end_ms": 90_000, "chunk_path": video_path}]

    def extract_clean_audio(self, video_path: str, out_wav: str, **kwargs) -> str:
        Path(out_wav).write_bytes(b"RIFF-WAV")
        return out_wav

    def extract_coarse_and_scenes(self, video_path: str, out_dir: str, **kwargs) -> dict:
        f1 = Path(out_dir) / "t_00000000.jpg"
        f2 = Path(out_dir) / "t_00002000.jpg"
        f1.write_bytes(b"jpg0")
        f2.write_bytes(b"jpg2")
        return {
            "duration_ms": 90_000,
            "scene_cuts_ms": [12400, 41200],
            "coarse_frames": [
                {"ms": 0, "local_path": str(f1)},
                {"ms": 2000, "local_path": str(f2)},
            ],
        }

    def slice_burst_frames(
        self, video_path: str, start_ms: int, end_ms: int, out_dir: str, **kwargs
    ) -> list[dict]:
        f1 = Path(out_dir) / f"t_{start_ms:08d}.jpg"
        f1.write_bytes(b"burst-jpg")
        return [{"ms": start_ms, "local_path": str(f1)}]

    def cut_proof_clip(self, video_path: str, start_ms: int, end_ms: int, out_mp4: str) -> str:
        Path(out_mp4).write_bytes(b"mp4-clip")
        return out_mp4

    def sample_silent_gaps(
        self, video_path: str, silent_windows_ms: list[tuple[int, int]], out_dir: str, step_s: int = 15
    ) -> list[dict]:
        results = []
        for ws, we in silent_windows_ms:
            p = Path(out_dir) / f"t_{ws:08d}.jpg"
            p.write_bytes(b"silent-jpg")
            results.append({"ms": ws, "local_path": str(p), "window_start_ms": ws, "window_end_ms": we})
        return results


def test_parse_job_input_sqs_and_env():
    sqs_event = {
        "Records": [
            {
                "body": json.dumps(
                    {
                        "detail": {
                            "object": {"key": "raw/vid_abc123/source.mp4"},
                        }
                    }
                )
            }
        ]
    }
    assert worker.parse_job_input(sqs_event=sqs_event, env={}) == (
        "vid_abc123",
        "raw/vid_abc123/source.mp4",
    )
    assert worker.parse_job_input(
        sqs_event=None, env={"VIDEO_ID": "vid_env", "RAW_S3_KEY": "raw/vid_env/source.mp4"}
    ) == ("vid_env", "raw/vid_env/source.mp4")


def test_worker_process_video_and_idempotency(tmp_path: Path):
    client = _MockS3()
    client.put_object("andaaz-se", "raw/vid_001/source.mp4", b"raw-video")

    manifest = worker.process_video(
        video_id="vid_001",
        raw_s3_key="raw/vid_001/source.mp4",
        client=client,
        media_core_mod=_StubMediaCore(),
        workspace_root=tmp_path,
    )
    assert manifest is not None
    assert manifest["video_id"] == "vid_001"
    assert len(manifest["chunks"]) == 1
    assert len(manifest["coarse_frames"]) == 2
    assert ("andaaz-se", "artifacts/vid_001/manifest.json") in client.objects
    assert ("andaaz-se", "audio/vid_001/chunk_00.wav") in client.objects
    assert ("andaaz-se", "frames/vid_001/coarse/t_00002000.jpg") in client.objects

    status = json.loads(
        client.objects[("andaaz-se", "artifacts/vid_001/status.json")]["Body"].decode("utf-8")
    )
    assert status["stage"] == "READY"
    # Workspace cleaned up in finally block
    assert not (tmp_path / "vid_001").exists()

    # Second run hits idempotency check and skips cleanly
    assert (
        worker.process_video(
            video_id="vid_001",
            raw_s3_key="raw/vid_001/source.mp4",
            client=client,
            media_core_mod=_StubMediaCore(),
            workspace_root=tmp_path,
        )
        is None
    )


def test_worker_marks_failed_on_error(tmp_path: Path):
    client = _MockS3()
    client.put_object("andaaz-se", "raw/vid_bad/source.mp4", b"raw-video")

    class _FailingCore(_StubMediaCore):
        def probe_video(self, video_path: str) -> dict:
            raise RuntimeError("corrupt mp4 stream")

    with pytest.raises(RuntimeError, match="corrupt mp4 stream"):
        worker.process_video(
            video_id="vid_bad",
            raw_s3_key="raw/vid_bad/source.mp4",
            client=client,
            media_core_mod=_FailingCore(),
            workspace_root=tmp_path,
        )

    status = json.loads(
        client.objects[("andaaz-se", "artifacts/vid_bad/status.json")]["Body"].decode("utf-8")
    )
    assert status["stage"] == "FAILED"
    assert "corrupt mp4 stream" in status["error"]
    assert not (tmp_path / "vid_bad").exists()


def test_clip_service_burst_clip_and_silent(tmp_path: Path):
    client = _MockS3()
    client.put_object("andaaz-se", "raw/vid_002/source.mp4", b"raw-video")
    stub = _StubMediaCore()

    # 1. slice_burst (miss -> downloads source once, uploads burst)
    burst1 = clip_service.slice_burst(
        "vid_002",
        "ev_01",
        start_ms=10_000,
        end_ms=12_000,
        expand_s=2,
        client=client,
        media_core_mod=stub,
        workspace_root=tmp_path,
    )
    assert burst1 == [
        {"ms": 10_000, "s3_uri": "s3://andaaz-se/frames/vid_002/burst/ev_01_exp2/t_00010000.jpg"}
    ]
    assert client.download_count == 1

    # 2. slice_burst (S3 cache hit -> no extra download)
    burst2 = clip_service.slice_burst(
        "vid_002",
        "ev_01",
        start_ms=10_000,
        end_ms=12_000,
        expand_s=2,
        client=client,
        media_core_mod=stub,
        workspace_root=tmp_path,
    )
    assert burst2 == burst1
    assert client.download_count == 1

    # 3. cut_clip (reuses warm local source.mp4 -> download_count stays 1!)
    clip1 = clip_service.cut_clip(
        "vid_002",
        "step_01",
        start_ms=10_000,
        end_ms=20_000,
        client=client,
        media_core_mod=stub,
        workspace_root=tmp_path,
    )
    assert clip1["s3_uri"] == "s3://andaaz-se/clips/vid_002/step_01.mp4"
    assert "op=get_object" in clip1["presigned_url"]
    assert client.download_count == 1

    # 4. extract_silent_frames from utterances.json
    client.put_object(
        "andaaz-se",
        "artifacts/vid_002/utterances.json",
        json.dumps(
            {
                "utterances": [
                    {"speaker": "spk_0", "background_voice": False, "start_ms": 0, "end_ms": 5000},
                    {"speaker": "spk_1", "background_voice": True, "start_ms": 8000, "end_ms": 12000},
                    {"speaker": "spk_0", "background_voice": False, "start_ms": 25000, "end_ms": 30000},
                ]
            }
        ).encode("utf-8"),
    )
    silent = clip_service.extract_silent_frames(
        "vid_002",
        client=client,
        media_core_mod=stub,
        workspace_root=tmp_path,
    )
    assert silent == [
        {
            "ms": 5000,
            "s3_uri": "s3://andaaz-se/frames/vid_002/silent/t_00005000.jpg",
            "window_start_ms": 5000,
            "window_end_ms": 25000,
        }
    ]


def test_derive_silent_windows_ignores_background_voice():
    utts = [
        {"start_ms": 0, "end_ms": 5_000, "background_voice": False},
        {"start_ms": 12_000, "end_ms": 13_000, "background_voice": True},
        {"start_ms": 30_000, "end_ms": 31_000, "background_voice": False},
        {"start_ms": 40_000, "end_ms": 41_000, "background_voice": False},
    ]
    assert clip_service.derive_silent_windows(utts) == [(5_000, 30_000)]
