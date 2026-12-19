"""Pure local-filesystem media, audio, and frame processing core (Person 1B).

Implements M-02, M-03, M-04 (core), M-05 (core), and M-06 without any AWS/S3
dependencies. All functions accept and return local filesystem paths.
"""

from __future__ import annotations

from fractions import Fraction
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import wave

import cv2
import numpy as np
from scenedetect import ContentDetector, SceneManager, open_video

_FFMPEG_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_FFMPEG_AUDIO_RE = re.compile(r"Stream\s+#\d+:\d+.*:\s*Audio:")


def _get_ffmpeg_exe() -> str:
    """Return path to the ffmpeg executable (PATH first, imageio-ffmpeg fallback)."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise FileNotFoundError(
            "ffmpeg executable not found in PATH and imageio-ffmpeg is not installed."
        ) from exc


def _get_ffprobe_exe() -> str | None:
    """Return path to ffprobe if available on PATH, else None."""
    return shutil.which("ffprobe")


def _parse_fps(rate_str: str | None) -> float:
    """Safely parse a rational FPS string such as '30000/1001' or '30'."""
    if not rate_str or rate_str == "0/0":
        return 0.0
    try:
        return float(Fraction(rate_str))
    except (ValueError, ZeroDivisionError):
        return 0.0


def _compute_sha256(file_path: str, block_size: int = 8 * 1024 * 1024) -> str:
    """Compute SHA-256 hex digest using streaming 8 MB reads."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as fh:
        while chunk := fh.read(block_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def _probe_duration_ms_only(video_path: str) -> int:
    """Return video duration in milliseconds using ffprobe or OpenCV/ffmpeg."""
    ffprobe = _get_ffprobe_exe()
    if ffprobe:
        res = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-print_format",
                "json",
                "-show_format",
                video_path,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        data = json.loads(res.stdout)
        return int(round(float(data["format"]["duration"]) * 1000))

    ffmpeg = _get_ffmpeg_exe()
    res = subprocess.run(
        [ffmpeg, "-i", video_path],
        check=False,
        capture_output=True,
        text=True,
    )
    match = _FFMPEG_DURATION_RE.search(res.stderr)
    if match:
        hours, minutes, seconds = match.groups()
        total_s = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
        return int(round(total_s * 1000))

    cap = cv2.VideoCapture(video_path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        if fps <= 0:
            raise ValueError(f"Unable to determine duration for {video_path}")
        return int(round((frames / fps) * 1000))
    finally:
        cap.release()


def probe_video(video_path: str) -> dict:
    """Probe video metadata and compute streaming SHA-256 (M-02).

    Returns:
        {"duration_ms": int, "fps": float, "width": int, "height": int, "sha256": str}
    """
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    ffprobe = _get_ffprobe_exe()
    if ffprobe:
        res = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                video_path,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        data = json.loads(res.stdout)
        streams = data.get("streams", [])
        video_streams = [s for s in streams if s.get("codec_type") == "video"]
        audio_streams = [s for s in streams if s.get("codec_type") == "audio"]

        if not video_streams:
            raise ValueError(f"No video stream found in {video_path}")
        if not audio_streams:
            raise ValueError(f"No audio stream found in {video_path}")

        v_stream = video_streams[0]
        duration_s = float(data.get("format", {}).get("duration") or v_stream.get("duration") or 0)
        if duration_s <= 0:
            raise ValueError(f"Invalid or zero duration in {video_path}")

        fps = _parse_fps(v_stream.get("avg_frame_rate")) or _parse_fps(
            v_stream.get("r_frame_rate")
        )
        width = int(v_stream["width"])
        height = int(v_stream["height"])
        duration_ms = int(round(duration_s * 1000))
    else:
        ffmpeg = _get_ffmpeg_exe()
        res = subprocess.run(
            [ffmpeg, "-i", video_path],
            check=False,
            capture_output=True,
            text=True,
        )
        if not _FFMPEG_AUDIO_RE.search(res.stderr):
            raise ValueError(f"No audio stream found in {video_path}")

        cap = cv2.VideoCapture(video_path)
        try:
            if not cap.isOpened():
                raise ValueError(f"Unable to open video stream in {video_path}")
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        finally:
            cap.release()

        match = _FFMPEG_DURATION_RE.search(res.stderr)
        if match:
            hours, minutes, seconds = match.groups()
            duration_ms = int(
                round((int(hours) * 3600 + int(minutes) * 60 + float(seconds)) * 1000)
            )
        elif fps > 0 and frame_count > 0:
            duration_ms = int(round((frame_count / fps) * 1000))
        else:
            raise ValueError(f"Invalid or zero duration in {video_path}")

    return {
        "duration_ms": duration_ms,
        "fps": fps,
        "width": width,
        "height": height,
        "sha256": _compute_sha256(video_path),
    }


def chunk_video(
    video_path: str,
    out_dir: str,
    threshold_ms: int = 480_000,
    chunk_ms: int = 600_000,
    overlap_ms: int = 30_000,
    min_tail_ms: int = 15_000,
) -> list[dict]:
    """Split videos longer than threshold_ms into overlapping chunks (M-02).

    A tail shorter than min_tail_ms is folded into the last chunk instead of becoming
    its own chunk, which would be almost entirely overlap (transcribed and paid twice).

    Returns:
        [{"idx": int, "start_ms": int, "end_ms": int, "chunk_path": str}, ...]
    """
    meta = probe_video(video_path)
    duration_ms = meta["duration_ms"]

    if duration_ms <= threshold_ms:
        return [
            {
                "idx": 0,
                "start_ms": 0,
                "end_ms": duration_ms,
                "chunk_path": video_path,
            }
        ]

    stride_ms = chunk_ms - overlap_ms
    if stride_ms <= 0:
        raise ValueError("chunk_ms must be greater than overlap_ms")

    os.makedirs(out_dir, exist_ok=True)
    ffmpeg = _get_ffmpeg_exe()
    chunks: list[dict] = []

    idx = 0
    start_ms = 0
    while start_ms < duration_ms:
        remaining_ms = duration_ms - start_ms
        target_dur_ms = remaining_ms if remaining_ms <= chunk_ms + min_tail_ms else chunk_ms
        chunk_path = os.path.join(out_dir, f"chunk_{idx:02d}.mp4")

        start_s = f"{start_ms / 1000.0:.3f}"
        dur_s = f"{target_dur_ms / 1000.0:.3f}"

        copy_cmd = [
            ffmpeg,
            "-y",
            "-ss",
            start_s,
            "-i",
            video_path,
            "-t",
            dur_s,
            "-c",
            "copy",
            chunk_path,
        ]
        try:
            subprocess.run(copy_cmd, check=True, capture_output=True, text=True)
            actual_dur_ms = _probe_duration_ms_only(chunk_path)
            if actual_dur_ms <= 0:
                raise ValueError("Stream-copied chunk has zero duration")
        except (subprocess.CalledProcessError, ValueError):
            fallback_cmd = [
                ffmpeg,
                "-y",
                "-ss",
                start_s,
                "-i",
                video_path,
                "-t",
                dur_s,
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-c:a",
                "aac",
                chunk_path,
            ]
            subprocess.run(fallback_cmd, check=True, capture_output=True, text=True)
            actual_dur_ms = _probe_duration_ms_only(chunk_path)

        chunks.append(
            {
                "idx": idx,
                "start_ms": start_ms,
                "end_ms": min(duration_ms, start_ms + actual_dur_ms),
                "chunk_path": chunk_path,
            }
        )

        if start_ms + target_dur_ms >= duration_ms:
            break
        start_ms += stride_ms
        idx += 1

    return chunks


def extract_clean_audio(
    video_path: str,
    out_wav: str,
    start_ms: int | None = None,
    dur_ms: int | None = None,
) -> str:
    """Extract 16 kHz mono PCM WAV with highpass + afftdn noise cleanup (M-02).

    start_ms/dur_ms cut the audio from the source with a decode-accurate seek
    (-ss after -i), so chunk audio starts exactly at start_ms instead of at the
    previous keyframe of a stream-copied chunk.
    """
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    parent = os.path.dirname(os.path.abspath(out_wav))
    if parent:
        os.makedirs(parent, exist_ok=True)

    ffmpeg = _get_ffmpeg_exe()
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            video_path,
            *(["-ss", f"{start_ms / 1000.0:.3f}"] if start_ms is not None else []),
            *(["-t", f"{dur_ms / 1000.0:.3f}"] if dur_ms is not None else []),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-af",
            "highpass=f=80,afftdn=nf=-25",
            "-c:a",
            "pcm_s16le",
            out_wav,
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    if not os.path.isfile(out_wav) or os.path.getsize(out_wav) == 0:
        raise RuntimeError(f"Failed to produce non-empty WAV at {out_wav}")

    ffprobe = _get_ffprobe_exe()
    if ffprobe:
        res = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-print_format",
                "json",
                "-show_streams",
                out_wav,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        streams = json.loads(res.stdout).get("streams", [])
        if not streams:
            raise RuntimeError(f"No audio stream found in output WAV {out_wav}")
        sample_rate = int(streams[0]["sample_rate"])
        channels = int(streams[0]["channels"])
    else:
        with wave.open(out_wav, "rb") as wf:
            sample_rate = wf.getframerate()
            channels = wf.getnchannels()

    if sample_rate != 16000 or channels != 1:
        raise RuntimeError(
            f"Unexpected WAV format ({sample_rate} Hz, {channels} ch) in {out_wav}"
        )

    return out_wav


def _detect_scenes_pyscenedetect(
    video_path: str, scene_thresh: float, duration_ms: int
) -> list[int]:
    """Detect scene cuts in milliseconds using PySceneDetect ContentDetector."""
    video = open_video(video_path)
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=scene_thresh))
    scene_manager.detect_scenes(video, show_progress=False)
    scene_list = scene_manager.get_scene_list()

    cuts_ms: list[int] = []
    for start_tc, _ in scene_list[1:]:
        ms = int(round(start_tc.seconds * 1000))
        if 0 <= ms <= duration_ms:
            cuts_ms.append(ms)
    return sorted(set(cuts_ms))


def extract_coarse_and_scenes(
    video_path: str,
    out_dir: str,
    fps: float = 0.5,
    width: int = 640,
    scene_thresh: float = 27.0,
) -> dict:
    """Extract coarse 0.5 FPS JPEGs named t_{ms:08d}.jpg and detect scene cuts (M-03).

    Returns:
        {"duration_ms": int, "scene_cuts_ms": list[int], "coarse_frames": [{"ms": int, "local_path": str}, ...]}
    """
    meta = probe_video(video_path)
    duration_ms = meta["duration_ms"]
    os.makedirs(out_dir, exist_ok=True)

    # Clean any stale temporary frame_%06d.jpg files before extraction.
    for stale in glob.glob(os.path.join(out_dir, "frame_*.jpg")):
        os.remove(stale)

    ffmpeg = _get_ffmpeg_exe()
    pattern = os.path.join(out_dir, "frame_%06d.jpg")
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            video_path,
            "-vf",
            f"fps={fps},scale={width}:-2",
            "-q:v",
            "4",
            pattern,
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    extracted = sorted(glob.glob(os.path.join(out_dir, "frame_*.jpg")))
    coarse_frames: list[dict] = []
    for k, tmp_path in enumerate(extracted, start=1):
        ms = int(round((k - 1) / fps * 1000))
        final_path = os.path.join(out_dir, f"t_{ms:08d}.jpg")
        os.replace(tmp_path, final_path)
        coarse_frames.append({"ms": ms, "local_path": final_path})

    scene_cuts_ms = _detect_scenes_pyscenedetect(video_path, scene_thresh, duration_ms)

    return {
        "duration_ms": duration_ms,
        "scene_cuts_ms": scene_cuts_ms,
        "coarse_frames": coarse_frames,
    }


def prune_burst_frames(
    frame_items: list[dict],
    max_frames: int = 5,
    blur_percentile: int = 20,
    min_diff: float = 2.0,
) -> list[dict]:
    """Prune blurry and near-static burst frames while preserving order (M-06).

    Always returns at least 1 frame when frame_items is non-empty so downstream
    vision stages can emit visibility='occluded' instead of failing on empty input.
    """
    if not frame_items:
        return []
    if len(frame_items) == 1:
        return list(frame_items)

    scored: list[dict] = []
    prev_kept_gray: np.ndarray | None = None

    for item in frame_items:
        gray = cv2.imread(item["local_path"], cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if prev_kept_gray is None:
            diff = None
            is_static = False
            prev_kept_gray = gray
        else:
            if prev_kept_gray.shape != gray.shape:
                gray_resized = cv2.resize(
                    gray, (prev_kept_gray.shape[1], prev_kept_gray.shape[0])
                )
                diff = float(cv2.absdiff(prev_kept_gray, gray_resized).mean())
            else:
                diff = float(cv2.absdiff(prev_kept_gray, gray).mean())
            is_static = diff < min_diff
            if not is_static:
                prev_kept_gray = gray

        scored.append(
            {
                "item": item,
                "sharpness": sharpness,
                "diff": diff,
                "is_static": is_static,
            }
        )

    if not scored:
        return [frame_items[0]]

    # 1. Remove near-static duplicates; keep at least the sharpest if all look static.
    non_static = [s for s in scored if not s["is_static"]]
    if not non_static:
        best = max(scored, key=lambda s: s["sharpness"])
        return [best["item"]]

    # 2. Remove bottom blur_percentile sharpest frames (steam/motion blur).
    if len(non_static) > 1 and blur_percentile > 0:
        sharpness_vals = np.array([s["sharpness"] for s in non_static], dtype=float)
        cutoff = float(np.percentile(sharpness_vals, blur_percentile))
        sharp_enough = [s for s in non_static if s["sharpness"] >= cutoff]
        if sharp_enough:
            non_static = sharp_enough

    # 3. Rank by combined normalized sharpness + motion and keep top max_frames.
    if len(non_static) > max_frames:
        max_sharp = max(s["sharpness"] for s in non_static) or 1.0
        diffs = [s["diff"] for s in non_static if s["diff"] is not None]
        max_diff = max(diffs) if diffs and max(diffs) > 0 else 1.0

        def _combined_score(entry: dict) -> float:
            sharp_norm = entry["sharpness"] / max_sharp
            diff_val = entry["diff"] if entry["diff"] is not None else max_diff * 0.5
            diff_norm = diff_val / max_diff
            return sharp_norm + diff_norm

        selected = sorted(non_static, key=_combined_score, reverse=True)[:max_frames]
    else:
        selected = non_static

    # Restore chronological order.
    selected.sort(key=lambda s: s["item"]["ms"])
    return [s["item"] for s in selected]


def slice_burst_frames(
    video_path: str,
    start_ms: int,
    end_ms: int,
    out_dir: str,
    fps: float = 3.0,
    expand_s: int = 0,
    max_frames: int = 5,
) -> list[dict]:
    """Extract high-FPS burst frames for a window and prune via M-06 (M-04 Core).

    Returns:
        [{"ms": int, "local_path": str}, ...] in chronological order.
    """
    duration_ms = probe_video(video_path)["duration_ms"]
    t0 = max(0, start_ms - expand_s * 1000)
    t1 = min(duration_ms, end_ms + expand_s * 1000)
    if t1 <= t0:
        raise ValueError(f"Invalid burst window after clamping: [{t0}, {t1}]")

    os.makedirs(out_dir, exist_ok=True)
    for stale in glob.glob(os.path.join(out_dir, "burst_*.jpg")):
        os.remove(stale)

    ffmpeg = _get_ffmpeg_exe()
    pattern = os.path.join(out_dir, "burst_%04d.jpg")
    # Place -ss BEFORE -i for fast input seeking on long videos (<4s target).
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-ss",
            f"{t0 / 1000.0:.3f}",
            "-i",
            video_path,
            "-t",
            f"{(t1 - t0) / 1000.0:.3f}",
            "-vf",
            f"fps={fps},scale=960:-2",
            "-q:v",
            "2",
            pattern,
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    extracted = sorted(glob.glob(os.path.join(out_dir, "burst_*.jpg")))
    frame_items: list[dict] = []
    for idx, tmp_path in enumerate(extracted):
        abs_ms = int(round(t0 + idx * (1000.0 / fps)))
        final_path = os.path.join(out_dir, f"t_{abs_ms:08d}.jpg")
        os.replace(tmp_path, final_path)
        frame_items.append({"ms": abs_ms, "local_path": final_path})

    pruned = prune_burst_frames(frame_items, max_frames=max_frames)
    kept_paths = {item["local_path"] for item in pruned}
    for item in frame_items:
        if item["local_path"] not in kept_paths and os.path.isfile(item["local_path"]):
            os.remove(item["local_path"])

    return pruned


def cut_proof_clip(
    video_path: str, start_ms: int, end_ms: int, out_mp4: str
) -> str:
    """Cut a browser-playable MP4 proof clip with +faststart (M-04 Core)."""
    duration_ms = probe_video(video_path)["duration_ms"]
    clamped_start = max(0, start_ms)
    clamped_end = min(duration_ms, end_ms)
    if clamped_start >= clamped_end:
        raise ValueError(
            f"Invalid clip bounds [{start_ms}, {end_ms}] for duration {duration_ms}ms"
        )

    parent = os.path.dirname(os.path.abspath(out_mp4))
    if parent:
        os.makedirs(parent, exist_ok=True)

    ffmpeg = _get_ffmpeg_exe()
    start_s = f"{clamped_start / 1000.0:.3f}"
    dur_s = f"{(clamped_end - clamped_start) / 1000.0:.3f}"

    try:
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-ss",
                start_s,
                "-i",
                video_path,
                "-t",
                dur_s,
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                out_mp4,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        if not os.path.isfile(out_mp4) or os.path.getsize(out_mp4) == 0:
            raise ValueError("Stream-copied proof clip is empty")
    except (subprocess.CalledProcessError, ValueError):
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-ss",
                start_s,
                "-i",
                video_path,
                "-t",
                dur_s,
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "26",
                "-c:a",
                "aac",
                "-movflags",
                "+faststart",
                out_mp4,
            ],
            check=True,
            capture_output=True,
            text=True,
        )

    return out_mp4


def sample_silent_gaps(
    video_path: str,
    silent_windows_ms: list[tuple[int, int]],
    out_dir: str,
    step_s: int = 15,
) -> list[dict]:
    """Sample 1 frame every step_s seconds for silence windows > 15s (M-05 Core).

    Returns:
        [{"ms": int, "local_path": str, "window_start_ms": int, "window_end_ms": int}, ...]
    """
    duration_ms = probe_video(video_path)["duration_ms"]
    os.makedirs(out_dir, exist_ok=True)
    ffmpeg = _get_ffmpeg_exe()
    step_ms = step_s * 1000
    if step_ms <= 0:
        raise ValueError("step_s must be positive")

    results: list[dict] = []
    for raw_start, raw_end in silent_windows_ms:
        win_start = max(0, raw_start)
        win_end = min(duration_ms, raw_end)
        if win_end - win_start <= 15_000:
            continue

        for ms in range(win_start, win_end, step_ms):
            out_path = os.path.join(out_dir, f"t_{ms:08d}.jpg")
            subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-ss",
                    f"{ms / 1000.0:.3f}",
                    "-i",
                    video_path,
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale=640:-2",
                    "-q:v",
                    "3",
                    out_path,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            results.append(
                {
                    "ms": ms,
                    "local_path": out_path,
                    "window_start_ms": win_start,
                    "window_end_ms": win_end,
                }
            )

    return results
