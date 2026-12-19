"""ECS Fargate Layer 1 ingestion orchestrator (1A.6 & 1A.10)."""

from __future__ import annotations

import importlib
import json
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.parse import unquote_plus

from services import s3_utils
from services.logging_utils import get_logger, log_stage

logger = get_logger("andaaz_se.worker")


def _get_media_core():
    """Import media.media_core lazily so tests can inject a stub."""
    return importlib.import_module("media.media_core")


def _file_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024) if path.is_file() else 0.0


def parse_job_input(
    sqs_event: dict[str, Any] | None = None,
    env: dict[str, str] | None = None,
) -> tuple[str, str]:
    """Extract (video_id, raw_s3_key) from an SQS/EventBridge event or env vars."""
    environ = env if env is not None else os.environ

    if sqs_event is None and environ.get("SQS_EVENT_JSON"):
        sqs_event = json.loads(environ["SQS_EVENT_JSON"])

    video_id = ""
    raw_s3_key = ""

    if sqs_event:
        body: Any = sqs_event
        if "Records" in sqs_event and sqs_event["Records"]:
            raw_body = sqs_event["Records"][0].get("body", "{}")
            body = json.loads(raw_body) if isinstance(raw_body, str) else raw_body

        if "detail" in body and isinstance(body["detail"], dict):
            raw_s3_key = unquote_plus(str(body["detail"].get("object", {}).get("key", "")))
        else:
            video_id = str(body.get("video_id", "")).strip()
            raw_s3_key = str(body.get("raw_s3_key", "")).strip()

    if not raw_s3_key:
        raw_s3_key = environ.get("RAW_S3_KEY", "").strip()
    if not video_id:
        video_id = environ.get("VIDEO_ID", "").strip()

    if not video_id and raw_s3_key.startswith("raw/"):
        parts = raw_s3_key.split("/")
        if len(parts) >= 2:
            video_id = parts[1]

    if not video_id or not raw_s3_key:
        raise ValueError("Both video_id and raw_s3_key are required to run worker.")
    return video_id, raw_s3_key


def _upload_frames_concurrent(
    frames: list[dict[str, Any]],
    video_id: str,
    bucket: str | None = None,
    client: Any = None,
    max_workers: int = 8,
) -> list[dict[str, Any]]:
    """Upload coarse frames concurrently and return manifest coarse_frames entries."""

    def _upload_one(frame: dict[str, Any]) -> dict[str, Any]:
        ms = int(frame["ms"])
        s3_uri = s3_utils.build_s3_uri(
            f"frames/{video_id}/coarse/t_{ms:08d}.jpg", bucket=bucket
        )
        s3_utils.upload_file(
            frame["local_path"], s3_uri, content_type="image/jpeg", client=client
        )
        return {"ms": ms, "s3_uri": s3_uri}

    uploaded: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_upload_one, frame) for frame in frames]
        for fut in as_completed(futures):
            uploaded.append(fut.result())

    uploaded.sort(key=lambda item: item["ms"])
    return uploaded


def process_video(
    video_id: str,
    raw_s3_key: str,
    bucket: str | None = None,
    client: Any = None,
    media_core_mod: Any = None,
    workspace_root: str | Path | None = None,
) -> dict[str, Any] | None:
    """Run Layer 1 ingestion for a single video and return the generated manifest (or None if skipped)."""
    manifest_uri = s3_utils.build_s3_uri(
        f"artifacts/{video_id}/manifest.json", bucket=bucket
    )
    if s3_utils.exists(manifest_uri, client=client):
        log_stage(logger, video_id, "SKIPPED_IDEMPOTENT", manifest_uri=manifest_uri)
        return None

    media_core = media_core_mod or _get_media_core()
    base_tmp = Path(workspace_root or os.environ.get("WORKSPACE_ROOT") or tempfile.gettempdir())
    work_dir = base_tmp / video_id
    chunks_dir = work_dir / "chunks"
    audio_dir = work_dir / "audio"
    coarse_dir = work_dir / "coarse"
    work_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)
    coarse_dir.mkdir(parents=True, exist_ok=True)

    try:
        # 1. INGESTING: download raw video and probe metadata
        t0 = time.perf_counter()
        s3_utils.update_status(video_id, "INGESTING", bucket=bucket, client=client)
        raw_s3_uri = s3_utils.build_s3_uri(raw_s3_key, bucket=bucket)
        local_source = work_dir / "source.mp4"
        s3_utils.download_file(raw_s3_uri, local_source, client=client)
        probe = media_core.probe_video(str(local_source))
        log_stage(
            logger,
            video_id,
            "INGESTING",
            elapsed_ms=(time.perf_counter() - t0) * 1000,
            file_size_mb=_file_size_mb(local_source),
        )

        # 2. CHUNKING: split (>12 min) and upload chunk MP4s
        t0 = time.perf_counter()
        s3_utils.update_status(video_id, "CHUNKING", bucket=bucket, client=client)
        raw_chunks = media_core.chunk_video(str(local_source), str(chunks_dir))
        for ch in raw_chunks:
            idx = int(ch["idx"])
            chunk_uri = s3_utils.build_s3_uri(
                f"chunks/{video_id}/chunk_{idx:02d}.mp4", bucket=bucket
            )
            s3_utils.upload_file(
                ch["chunk_path"], chunk_uri, content_type="video/mp4", client=client
            )
        log_stage(
            logger,
            video_id,
            "CHUNKING",
            elapsed_ms=(time.perf_counter() - t0) * 1000,
            chunk_count=len(raw_chunks),
        )

        # 3. AUDIO_DONE: extract 16 kHz mono cleaned WAVs per chunk and upload
        t0 = time.perf_counter()
        manifest_chunks: list[dict[str, Any]] = []
        for ch in raw_chunks:
            idx = int(ch["idx"])
            local_wav = audio_dir / f"chunk_{idx:02d}.wav"
            # Cut from the source, not the stream-copied chunk: copy-mode chunks start at
            # the previous keyframe, which would shift every transcript timestamp.
            out_wav = media_core.extract_clean_audio(
                str(local_source),
                str(local_wav),
                start_ms=int(ch["start_ms"]),
                dur_ms=int(ch["end_ms"]) - int(ch["start_ms"]),
            )
            audio_uri = s3_utils.build_s3_uri(
                f"audio/{video_id}/chunk_{idx:02d}.wav", bucket=bucket
            )
            s3_utils.upload_file(out_wav, audio_uri, content_type="audio/wav", client=client)
            manifest_chunks.append(
                {
                    "idx": idx,
                    "start_ms": int(ch["start_ms"]),
                    "end_ms": int(ch["end_ms"]),
                    "audio_s3": audio_uri,
                }
            )
        s3_utils.update_status(
            video_id,
            "AUDIO_DONE",
            detail={"chunk_count": len(manifest_chunks)},
            bucket=bucket,
            client=client,
        )
        log_stage(
            logger,
            video_id,
            "AUDIO_DONE",
            elapsed_ms=(time.perf_counter() - t0) * 1000,
            chunk_count=len(manifest_chunks),
        )

        # 4. COARSE_DONE: extract 0.5 FPS frames + scene cuts and batch-upload
        t0 = time.perf_counter()
        coarse_result = media_core.extract_coarse_and_scenes(
            str(local_source), str(coarse_dir)
        )
        coarse_frames = _upload_frames_concurrent(
            coarse_result["coarse_frames"], video_id, bucket=bucket, client=client
        )
        s3_utils.update_status(
            video_id,
            "COARSE_DONE",
            detail={"frame_count": len(coarse_frames)},
            bucket=bucket,
            client=client,
        )
        log_stage(
            logger,
            video_id,
            "COARSE_DONE",
            elapsed_ms=(time.perf_counter() - t0) * 1000,
            frame_count=len(coarse_frames),
        )

        # 5. READY: assemble and upload manifest.json
        manifest = {
            "video_id": video_id,
            "sha256": probe["sha256"],
            "duration_ms": int(probe["duration_ms"]),
            "chunks": manifest_chunks,
            "scene_cuts_ms": [int(ms) for ms in coarse_result["scene_cuts_ms"]],
            "coarse_frames": coarse_frames,
        }
        s3_utils.write_json(manifest, manifest_uri, client=client)
        s3_utils.update_status(
            video_id,
            "READY",
            detail={"duration_ms": manifest["duration_ms"], "frame_count": len(coarse_frames)},
            bucket=bucket,
            client=client,
        )
        log_stage(
            logger,
            video_id,
            "READY",
            frame_count=len(coarse_frames),
            duration_ms=manifest["duration_ms"],
        )
        return manifest

    except Exception as exc:
        log_stage(logger, video_id, "FAILED", error=str(exc))
        try:
            s3_utils.update_status(
                video_id,
                "FAILED",
                error=str(exc),
                bucket=bucket,
                client=client,
            )
        except Exception:
            pass
        raise
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def main() -> int:
    """CLI entrypoint for ECS Fargate worker."""
    try:
        video_id, raw_s3_key = parse_job_input()
        manifest = process_video(video_id=video_id, raw_s3_key=raw_s3_key)
        if manifest is None:  # Layer 1 already done on an earlier run; Layer 2 may not be
            manifest = s3_utils.read_json(
                s3_utils.build_s3_uri(f"artifacts/{video_id}/manifest.json")
            )
        if os.environ.get("RUN_LAYER2", "1") != "0":
            from discourse import pipeline

            pipeline.run(video_id, manifest)
        return 0
    except Exception as exc:
        sys.stderr.write(f"Worker failed: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
