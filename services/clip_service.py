"""On-demand burst frame, proof clip, and silent-gap frame service (1A.7 & 1A.9)."""

from __future__ import annotations

import importlib
import os
import re
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from services import s3_utils
from services.logging_utils import get_logger, log_stage

logger = get_logger("andaaz_se.clip_service")

_FRAME_TS_RE = re.compile(r"t_(\d+)\.jpg$")
_DEFAULT_CACHE_CAP_BYTES = 4 * 1024 * 1024 * 1024  # 4 GB warm-worker disk cap


def _get_media_core():
    """Import media.media_core lazily so tests can inject a stub."""
    return importlib.import_module("media.media_core")


def _cache_root(workspace_root: str | Path | None = None) -> Path:
    return Path(
        workspace_root
        or os.environ.get("CLIP_CACHE_ROOT")
        or os.environ.get("WORKSPACE_ROOT")
        or tempfile.gettempdir()
    )


def _evict_cache_if_needed(cache_root: Path, max_bytes: int = _DEFAULT_CACHE_CAP_BYTES) -> None:
    """Evict oldest cached video source directories when total cached source.mp4 size exceeds max_bytes."""
    entries: list[tuple[float, int, Path]] = []
    total_bytes = 0
    for src in cache_root.glob("*/source.mp4"):
        if src.is_file():
            stat = src.stat()
            total_bytes += stat.st_size
            entries.append((stat.st_mtime, stat.st_size, src.parent))

    if total_bytes <= max_bytes:
        return

    entries.sort(key=lambda item: item[0])  # oldest mtime first
    for _, size, video_dir in entries:
        if total_bytes <= max_bytes:
            break
        shutil.rmtree(video_dir, ignore_errors=True)
        total_bytes -= size


def _ensure_local_source(
    video_id: str,
    bucket: str | None = None,
    client: Any = None,
    workspace_root: str | Path | None = None,
    cache_cap_bytes: int = _DEFAULT_CACHE_CAP_BYTES,
) -> Path:
    """Return local cached path to source.mp4, downloading from S3 only on cache miss."""
    root = _cache_root(workspace_root)
    video_dir = root / video_id
    local_source = video_dir / "source.mp4"
    if local_source.is_file() and local_source.stat().st_size > 0:
        os.utime(local_source, None)  # refresh mtime for LRU eviction
        return local_source

    _evict_cache_if_needed(root, max_bytes=cache_cap_bytes)
    video_dir.mkdir(parents=True, exist_ok=True)
    raw_uri = s3_utils.build_s3_uri(f"raw/{video_id}/source.mp4", bucket=bucket)
    s3_utils.download_file(raw_uri, local_source, client=client)
    return local_source


def _parse_ms_from_uri(s3_uri: str) -> int:
    match = _FRAME_TS_RE.search(s3_uri)
    if not match:
        raise ValueError(f"Unexpected frame URI format: {s3_uri!r}")
    return int(match.group(1))


def _upload_batch_jpegs(
    items: list[tuple[str | Path, str]],
    client: Any = None,
    max_workers: int = 8,
) -> None:
    """Upload (local_path, s3_uri) JPEG pairs concurrently."""
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(
                s3_utils.upload_file,
                local_path,
                s3_uri,
                "image/jpeg",
                client,
            )
            for local_path, s3_uri in items
        ]
        for fut in as_completed(futures):
            fut.result()


def slice_burst(
    video_id: str,
    event_id: str,
    start_ms: int,
    end_ms: int,
    fps: float = 3.0,
    expand_s: int = 0,
    max_frames: int = 5,
    bucket: str | None = None,
    client: Any = None,
    media_core_mod: Any = None,
    workspace_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Slice, prune, and upload burst frames for an event, returning sorted S3 URIs."""
    t0 = time.perf_counter()
    prefix = f"frames/{video_id}/burst/{event_id}_exp{expand_s}/"
    prefix_uri = s3_utils.build_s3_uri(prefix, bucket=bucket)

    cached_uris = s3_utils.list_objects(prefix_uri, client=client)
    if cached_uris:
        result = sorted(
            [{"ms": _parse_ms_from_uri(uri), "s3_uri": uri} for uri in cached_uris],
            key=lambda item: item["ms"],
        )
        log_stage(
            logger,
            video_id,
            "SLICE_BURST_CACHE_HIT",
            elapsed_ms=(time.perf_counter() - t0) * 1000,
            frame_count=len(result),
            event_id=event_id,
            expand_s=expand_s,
        )
        return result

    media_core = media_core_mod or _get_media_core()
    local_source = _ensure_local_source(
        video_id, bucket=bucket, client=client, workspace_root=workspace_root
    )

    with tempfile.TemporaryDirectory(prefix=f"burst_{video_id}_") as tmp_dir:
        frames = media_core.slice_burst_frames(
            str(local_source),
            start_ms=start_ms,
            end_ms=end_ms,
            out_dir=tmp_dir,
            fps=fps,
            expand_s=expand_s,
            max_frames=max_frames,
        )
        uploads: list[tuple[str, str]] = []
        results: list[dict[str, Any]] = []
        for frame in frames:
            ms = int(frame["ms"])
            s3_uri = s3_utils.build_s3_uri(f"{prefix}t_{ms:08d}.jpg", bucket=bucket)
            uploads.append((frame["local_path"], s3_uri))
            results.append({"ms": ms, "s3_uri": s3_uri})

        _upload_batch_jpegs(uploads, client=client)

    results.sort(key=lambda item: item["ms"])
    log_stage(
        logger,
        video_id,
        "SLICE_BURST",
        elapsed_ms=(time.perf_counter() - t0) * 1000,
        frame_count=len(results),
        event_id=event_id,
        expand_s=expand_s,
    )
    return results


def cut_clip(
    video_id: str,
    step_id: str,
    start_ms: int,
    end_ms: int,
    bucket: str | None = None,
    client: Any = None,
    media_core_mod: Any = None,
    workspace_root: str | Path | None = None,
    expires_s: int = 3600,
) -> dict[str, str]:
    """Cut or fetch cached browser-playable proof clip and return s3_uri + presigned_url."""
    t0 = time.perf_counter()
    clip_uri = s3_utils.build_s3_uri(f"clips/{video_id}/{step_id}.mp4", bucket=bucket)

    if s3_utils.exists(clip_uri, client=client):
        url = s3_utils.presign_get(clip_uri, expires_s=expires_s, client=client)
        log_stage(
            logger,
            video_id,
            "CUT_CLIP_CACHE_HIT",
            elapsed_ms=(time.perf_counter() - t0) * 1000,
            step_id=step_id,
        )
        return {"s3_uri": clip_uri, "presigned_url": url}

    media_core = media_core_mod or _get_media_core()
    local_source = _ensure_local_source(
        video_id, bucket=bucket, client=client, workspace_root=workspace_root
    )

    with tempfile.TemporaryDirectory(prefix=f"clip_{video_id}_") as tmp_dir:
        out_mp4 = str(Path(tmp_dir) / f"{step_id}.mp4")
        produced = media_core.cut_proof_clip(
            str(local_source), start_ms=start_ms, end_ms=end_ms, out_mp4=out_mp4
        )
        s3_utils.upload_file(produced, clip_uri, content_type="video/mp4", client=client)

    url = s3_utils.presign_get(clip_uri, expires_s=expires_s, client=client)
    log_stage(
        logger,
        video_id,
        "CUT_CLIP",
        elapsed_ms=(time.perf_counter() - t0) * 1000,
        step_id=step_id,
    )
    return {"s3_uri": clip_uri, "presigned_url": url}


def derive_silent_windows(
    utterances_payload: Any,
    min_gap_ms: int = 15_000,
) -> list[tuple[int, int]]:
    """Compute silence windows > min_gap_ms between consecutive non-background utterances."""
    utterances = (
        utterances_payload.get("utterances", [])
        if isinstance(utterances_payload, dict)
        else utterances_payload
    )
    foreground = [
        u
        for u in utterances
        if not u.get("is_background", False)
        and str(u.get("speaker", "")).lower() != "background"
    ]
    foreground.sort(key=lambda u: int(u["start_ms"]))

    windows: list[tuple[int, int]] = []
    for prev, curr in zip(foreground, foreground[1:]):
        gap_start = int(prev["end_ms"])
        gap_end = int(curr["start_ms"])
        if gap_end - gap_start > min_gap_ms:
            windows.append((gap_start, gap_end))
    return windows


def extract_silent_frames(
    video_id: str,
    silent_windows_ms: list[tuple[int, int]] | None = None,
    step_s: int = 15,
    bucket: str | None = None,
    client: Any = None,
    media_core_mod: Any = None,
    workspace_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Sample and upload frames for silent gaps > 15s (M-05)."""
    t0 = time.perf_counter()
    if silent_windows_ms is None:
        utterances_uri = s3_utils.build_s3_uri(
            f"artifacts/{video_id}/utterances.json", bucket=bucket
        )
        utterances_payload = s3_utils.read_json(utterances_uri, client=client)
        silent_windows_ms = derive_silent_windows(utterances_payload, min_gap_ms=15_000)

    if not silent_windows_ms:
        return []

    media_core = media_core_mod or _get_media_core()
    local_source = _ensure_local_source(
        video_id, bucket=bucket, client=client, workspace_root=workspace_root
    )

    with tempfile.TemporaryDirectory(prefix=f"silent_{video_id}_") as tmp_dir:
        sampled = media_core.sample_silent_gaps(
            str(local_source),
            silent_windows_ms=silent_windows_ms,
            out_dir=tmp_dir,
            step_s=step_s,
        )
        uploads: list[tuple[str, str]] = []
        results: list[dict[str, Any]] = []
        for item in sampled:
            ms = int(item["ms"])
            s3_uri = s3_utils.build_s3_uri(
                f"frames/{video_id}/silent/t_{ms:08d}.jpg", bucket=bucket
            )
            uploads.append((item["local_path"], s3_uri))
            results.append(
                {
                    "ms": ms,
                    "s3_uri": s3_uri,
                    "window_start_ms": int(item["window_start_ms"]),
                    "window_end_ms": int(item["window_end_ms"]),
                }
            )

        _upload_batch_jpegs(uploads, client=client)

    results.sort(key=lambda item: item["ms"])
    log_stage(
        logger,
        video_id,
        "SILENT_FRAMES",
        elapsed_ms=(time.perf_counter() - t0) * 1000,
        frame_count=len(results),
    )
    return results
