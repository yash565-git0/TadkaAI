"""Unit tests for media/media_core.py (Person 1B)."""

from __future__ import annotations

import os
import re
import wave
from pathlib import Path

import cv2
import numpy as np
import pytest

from media import media_core

REPO_ROOT = Path(__file__).resolve().parents[2]
SHORT_VIDEO = str(REPO_ROOT / "WhatsApp Video 2026-12-17 at 20.26.37.mp4")
LONG_VIDEO = str(REPO_ROOT / "WhatsApp Video 2026-12-17 at 20.21.08.mp4")

FRAME_NAME_RE = re.compile(r"^t_\d{8}\.jpg$")


def _assert_fixtures_exist() -> None:
    assert os.path.isfile(SHORT_VIDEO), f"Missing short test video: {SHORT_VIDEO}"
    assert os.path.isfile(LONG_VIDEO), f"Missing long test video: {LONG_VIDEO}"


def test_probe_video_metadata_and_deterministic_sha256() -> None:
    _assert_fixtures_exist()
    meta1 = media_core.probe_video(SHORT_VIDEO)
    meta2 = media_core.probe_video(SHORT_VIDEO)

    assert meta1["duration_ms"] > 0
    assert meta1["fps"] > 0
    assert meta1["width"] > 0
    assert meta1["height"] > 0
    assert len(meta1["sha256"]) == 64
    assert meta1["sha256"] == meta2["sha256"]


def test_chunk_video_under_threshold_returns_single_chunk(tmp_path: Path) -> None:
    _assert_fixtures_exist()
    chunks = media_core.chunk_video(SHORT_VIDEO, str(tmp_path))

    assert len(chunks) == 1
    assert chunks[0]["idx"] == 0
    assert chunks[0]["start_ms"] == 0
    assert chunks[0]["end_ms"] > 0
    assert chunks[0]["chunk_path"] == SHORT_VIDEO


def test_chunk_video_over_threshold_produces_overlapping_chunks(tmp_path: Path) -> None:
    _assert_fixtures_exist()
    # Long fixture is ~504s (~8.4 min), which exceeds the default 8-min (480_000 ms)
    # threshold; use 240s chunks with 30s overlap to exercise multi-chunk splitting.
    chunks = media_core.chunk_video(
        LONG_VIDEO,
        str(tmp_path),
        chunk_ms=240_000,
        overlap_ms=30_000,
    )

    assert len(chunks) >= 2
    for idx, chunk in enumerate(chunks):
        assert chunk["idx"] == idx
        assert os.path.isfile(chunk["chunk_path"])
        assert chunk["end_ms"] > chunk["start_ms"]

    # Verify ~30s overlap between consecutive chunks (keyframe snapping tolerance).
    overlap_ms = chunks[0]["end_ms"] - chunks[1]["start_ms"]
    assert 20_000 <= overlap_ms <= 40_000


def test_extract_clean_audio_16khz_mono_wav(tmp_path: Path) -> None:
    _assert_fixtures_exist()
    out_wav = str(tmp_path / "clean.wav")
    result = media_core.extract_clean_audio(SHORT_VIDEO, out_wav)

    assert result == out_wav
    assert os.path.isfile(out_wav)
    assert os.path.getsize(out_wav) > 0

    with wave.open(out_wav, "rb") as wf:
        assert wf.getframerate() == 16000
        assert wf.getnchannels() == 1


def test_extract_coarse_and_scenes_naming_and_bounds(tmp_path: Path) -> None:
    _assert_fixtures_exist()
    result = media_core.extract_coarse_and_scenes(SHORT_VIDEO, str(tmp_path))

    duration_ms = result["duration_ms"]
    assert duration_ms > 0

    scene_cuts = result["scene_cuts_ms"]
    assert scene_cuts == sorted(scene_cuts)
    assert all(0 <= ms <= duration_ms for ms in scene_cuts)

    coarse = result["coarse_frames"]
    assert len(coarse) > 0
    for item in coarse:
        path = Path(item["local_path"])
        assert path.is_file()
        assert FRAME_NAME_RE.match(path.name), f"Bad frame name: {path.name}"


def test_slice_burst_frames_expand_and_chronological_limit(tmp_path: Path) -> None:
    _assert_fixtures_exist()
    dir_base = tmp_path / "base"
    dir_exp = tmp_path / "expanded"

    base = media_core.slice_burst_frames(
        SHORT_VIDEO, start_ms=10_000, end_ms=14_000, out_dir=str(dir_base), expand_s=0
    )
    expanded = media_core.slice_burst_frames(
        SHORT_VIDEO, start_ms=10_000, end_ms=14_000, out_dir=str(dir_exp), expand_s=2
    )

    for frames in (base, expanded):
        assert 1 <= len(frames) <= 5
        timestamps = [f["ms"] for f in frames]
        assert timestamps == sorted(timestamps)
        for f in frames:
            assert os.path.isfile(f["local_path"])
            assert FRAME_NAME_RE.match(Path(f["local_path"]).name)

    assert expanded[0]["ms"] >= 8_000
    assert expanded[-1]["ms"] <= 16_000


def test_prune_burst_frames_keeps_at_least_one_when_all_static_or_blurry(
    tmp_path: Path,
) -> None:
    # Create 4 identical black frames -> all static duplicates; pruner must keep 1.
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    items = []
    for i in range(4):
        p = str(tmp_path / f"t_{i * 1000:08d}.jpg")
        cv2.imwrite(p, img)
        items.append({"ms": i * 1000, "local_path": p})

    pruned = media_core.prune_burst_frames(items, max_frames=5)
    assert len(pruned) == 1


def test_cut_proof_clip_playable_and_duration_within_tolerance(tmp_path: Path) -> None:
    _assert_fixtures_exist()
    out_mp4 = str(tmp_path / "proof.mp4")
    result = media_core.cut_proof_clip(
        SHORT_VIDEO, start_ms=5_000, end_ms=12_000, out_mp4=out_mp4
    )

    assert result == out_mp4
    assert os.path.isfile(out_mp4)
    assert os.path.getsize(out_mp4) > 0

    meta = media_core.probe_video(out_mp4)
    # Keyframe-aligned stream copy can differ by a few seconds.
    assert 3_000 <= meta["duration_ms"] <= 15_000


def test_sample_silent_gaps_filters_short_windows_and_samples_15s(
    tmp_path: Path,
) -> None:
    _assert_fixtures_exist()
    windows = [
        (0, 10_000),      # 10s -> <= 15s, must be ignored
        (15_000, 50_000), # 35s -> > 15s, should emit 15000, 30000, 45000
    ]
    samples = media_core.sample_silent_gaps(
        SHORT_VIDEO, windows, str(tmp_path), step_s=15
    )

    assert [s["ms"] for s in samples] == [15_000, 30_000, 45_000]
    for s in samples:
        assert os.path.isfile(s["local_path"])
        assert FRAME_NAME_RE.match(Path(s["local_path"]).name)
        assert s["window_start_ms"] == 15_000
        assert s["window_end_ms"] == 50_000


def test_extract_clean_audio_seek_is_sample_accurate(tmp_path: Path) -> None:
    """Audio cut at start_ms must begin exactly there, not at the previous keyframe."""
    import shutil
    import subprocess

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg not on PATH")
    src = tmp_path / "src.mp4"
    # Silence for 4 s then a tone; keyframes only every 10 s.
    subprocess.run(
        [ffmpeg, "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "aevalsrc='if(gte(t,4),sin(2*PI*440*t),0)':s=16000:d=12",
         "-f", "lavfi", "-i", "testsrc=size=160x120:rate=25",
         "-t", "12", "-g", "250", "-c:v", "libx264", "-c:a", "aac", str(src)],
        check=True,
    )
    out_wav = str(tmp_path / "cut.wav")
    media_core.extract_clean_audio(str(src), out_wav, start_ms=4000, dur_ms=6000)

    with wave.open(out_wav, "rb") as wf:
        assert abs(wf.getnframes() / wf.getframerate() - 6.0) < 0.1
        head = np.frombuffer(wf.readframes(1600), dtype=np.int16)  # first 0.1 s
    assert np.abs(head).mean() > 500, "cut starts in silence: seek snapped to a keyframe"


def test_chunk_video_folds_short_tail_into_last_chunk(tmp_path: Path) -> None:
    """80.2 s video, 50 s chunks, 20 s overlap: the last 0.2 s must not become a third chunk."""
    import shutil
    import subprocess

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg not on PATH")
    src = tmp_path / "src.mp4"
    subprocess.run(
        [ffmpeg, "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=25",
         "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "80.2", "-g", "25",
         "-c:v", "libx264", "-c:a", "aac", str(src)],
        check=True,
    )
    chunks = media_core.chunk_video(
        str(src), str(tmp_path / "out"), threshold_ms=60_000, chunk_ms=50_000, overlap_ms=20_000, min_tail_ms=5_000
    )
    assert [c["start_ms"] for c in chunks] == [0, 30_000]
    assert chunks[-1]["end_ms"] >= 80_000
