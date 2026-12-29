# TadkaAI

**TadkaAI** is a serverless video-ingestion, media-processing, and clip-extraction pipeline built with **Python**, **AWS Lambda**, **Amazon S3**, **Amazon ECS**, **FFmpeg**, **PySceneDetect**, **OpenCV**, **NumPy**, **Docker**, and **pytest**.

## Architecture Highlights

- **Serverless Upload & Status Lambdas (`services/`)**: Handles upload initiation and job status queries via `upload_lambda.py` and `status_lambda.py`, backed by `s3_utils.py` and structured logging (`logging_utils.py`).
- **Containerized Worker (`services/worker.py`)**: ECS-ready worker (`Dockerfile`, `ecs_task_def.json`) integrating `clip_service.py` for downstream video processing.
- **Pure Local Media Processing Core (`media/media_core.py`)**:
  - `probe_video` (`M-02`): Extracts `duration_ms`, `fps`, `width`, `height`, audio presence, and streaming 8 MB-block SHA-256 checksum.
  - `chunk_video` (`M-02`): Single chunk for `<= 8 min` (`480,000 ms`), overlapping chunks (`600,000 ms` / `30,000 ms` overlap) for longer videos via `-c copy` with `libx264`/`aac` fallback.
  - `extract_clean_audio` (`M-02`): Extracts 16 kHz mono `pcm_s16le` WAV with `highpass=f=80,afftdn=nf=-25` filtering.
  - `extract_coarse_and_scenes` (`M-03`): Samples `0.5 FPS` 640px frames and detects `scene_cuts_ms` via PySceneDetect `ContentDetector`.
  - `slice_burst_frames` & `cut_proof_clip` (`M-04`): Fast-seek 3 FPS burst extraction (960px) and browser-playable `-movflags +faststart` MP4 clip cutting.
  - `prune_burst_frames` (`M-06`) & `sample_silent_gaps` (`M-05`): Filters duplicate/blurry frames (`cv2.absdiff`, `cv2.Laplacian`) and samples silent gaps `> 15,000 ms`.

## Project Structure

```text
.
├── media/
│   ├── media_core.py              # FFmpeg / OpenCV / PySceneDetect media pipeline
│   ├── requirements-media.txt     # Media-core dependencies
│   ├── PERSON_1B_STATUS.md        # Implementation status note
│   └── tests/test_media_core.py   # 9 unit tests for media_core.py
├── mocks/manifest.json            # Local mock manifest fixture
├── services/
│   ├── upload_lambda.py           # AWS Lambda upload handler
│   ├── status_lambda.py           # AWS Lambda status handler
│   ├── worker.py                  # ECS worker entrypoint
│   ├── clip_service.py            # Clip processing service
│   ├── s3_utils.py                # S3 helpers
│   ├── logging_utils.py           # Structured logging helpers
│   └── tests/                     # Lambda, S3 & worker unit tests
├── Dockerfile
├── ecs_task_def.json
└── requirements.txt
```

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r media/requirements-media.txt
```

## Handlers & Entrypoints

- `services/upload_lambda.py:lambda_handler` — AWS Lambda upload handler
- `services/status_lambda.py:lambda_handler` — AWS Lambda job status handler
- `services/worker.py:main` — Containerized ECS worker entrypoint
- `media/media_core.py` — Standalone local media/audio/frame processing library

## Testing

```bash
pytest media/tests/test_media_core.py -v
pytest services/tests -v
```
