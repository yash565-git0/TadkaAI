# Person 1B — Implementation Summary

**Branch:** `person-1b`  
**Scope Completed:** Section 2 (1B contract) & Section 4 (`1B.1`–`1B.10`)  
**Not Included:** Person 1A cloud/AWS tasks (Section 3) and Joint Integration/Handoff (Section 5)

---

## Implemented Files

- `media/requirements-media.txt` — Python dependencies: `scenedetect[opencv]`, `opencv-python-headless`, `numpy`, `pytest`.
- `media/__init__.py` & `media/tests/__init__.py` — package markers.
- `media/media_core.py` — pure local-filesystem media, audio, and frame processing core (no AWS/S3 dependencies):
  - `probe_video(video_path)` (`M-02`): extracts `duration_ms`, `fps`, `width`, `height`, verifies an audio stream exists, and computes streaming 8 MB-block `sha256` (uses `ffprobe` when on `PATH`, with `ffmpeg` + OpenCV fallback).
  - `chunk_video(video_path, out_dir, threshold_ms=480_000, chunk_ms=600_000, overlap_ms=30_000)` (`M-02`): returns a single chunk when `duration_ms <= 480_000` (8 minutes), or splits longer videos into overlapping chunks using fast `-c copy` with `libx264`/`aac` fallback.
  - `extract_clean_audio(video_path, out_wav)` (`M-02`): extracts 16 kHz mono `pcm_s16le` WAV with `highpass=f=80,afftdn=nf=-25` and validates output sample rate and channel count.
  - `extract_coarse_and_scenes(video_path, out_dir, fps=0.5, width=640, scene_thresh=27.0)` (`M-03`): extracts `0.5 FPS` 640px JPEGs named `t_{ms:08d}.jpg` and detects `scene_cuts_ms` via PySceneDetect `ContentDetector`.
  - `slice_burst_frames(video_path, start_ms, end_ms, out_dir, fps=3.0, expand_s=0, max_frames=5)` (`M-04` Core): seeks with `-ss` before `-i` at 960px width, renames frames to `t_{ms:08d}.jpg`, and prunes via `M-06`.
  - `cut_proof_clip(video_path, start_ms, end_ms, out_mp4)` (`M-04` Core): cuts browser-playable MP4 clips with `-movflags +faststart` using stream-copy and `libx264`/`aac` fallback.
  - `prune_burst_frames(frame_items, max_frames=5, blur_percentile=20, min_diff=2.0)` (`M-06`, P1): filters near-static duplicates (`cv2.absdiff`) and blurry frames (`cv2.Laplacian`), ranks by combined sharpness + motion, restores chronological order, and always retains at least 1 frame when input is non-empty.
  - `sample_silent_gaps(video_path, silent_windows_ms, out_dir, step_s=15)` (`M-05`, P1): samples 1 frame every 15s (`t_{ms:08d}.jpg`) only for silence windows `> 15_000 ms`.
- `media/tests/test_media_core.py` — 9 unit tests covering all `media_core.py` functions against the local `.mp4` fixtures.
- `.gitignore` — excludes Python caches and media binaries (`*.mp4`, `*.mov`, `*.wav`, `*.jpg`).

---

## Verification

- `pytest media/tests/test_media_core.py -v`: **9 passed in 27.03s**.
