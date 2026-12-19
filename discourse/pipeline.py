"""Layers 2 & 3 orchestration: manifest.json -> utterances.json + recipe_state.json.

Runs inside the Fargate worker right after Layer 1. Idempotent: skipped when
recipe_state.json already exists. Transcribe jobs are reused across reruns.
"""

from __future__ import annotations

import os
import time
from typing import Any, Callable

from discourse import agent, asr, sarvam_asr
from discourse.schemas import RecipeState
from services import s3_utils
from services.logging_utils import get_logger, log_stage

logger = get_logger("andaaz_se.pipeline")


def run(
    video_id: str,
    manifest: dict[str, Any],
    bucket: str | None = None,
    s3_client: Any = None,
    transcribe_client: Any = None,
    sarvam_client: Any = None,
    models: tuple[Any, Any | None] | None = None,
    new_agent: Callable[..., Any] = agent.default_agent_factory,
) -> dict[str, Any] | None:
    """Return the recipe_state dict, or None if this video was already processed."""
    state_uri = s3_utils.build_s3_uri(f"artifacts/{video_id}/recipe_state.json", bucket=bucket)
    utt_uri = s3_utils.build_s3_uri(f"artifacts/{video_id}/utterances.json", bucket=bucket)
    if s3_utils.exists(state_uri, client=s3_client):
        log_stage(logger, video_id, "LAYER2_SKIPPED_IDEMPOTENT")
        return None

    def status(stage: str, **detail: Any) -> None:
        s3_utils.update_status(video_id, stage, detail=detail or None, bucket=bucket, client=s3_client)

    try:
        t0 = time.perf_counter()
        status("TRANSCRIBING", chunk_count=len(manifest["chunks"]))
        if os.environ.get("ASR_BACKEND", "transcribe") == "sarvam":
            words = sarvam_asr.transcribe_manifest(
                video_id, manifest, bucket=bucket, s3_client=s3_client, sarvam_client=sarvam_client
            )
        else:
            if transcribe_client is None:
                import boto3

                transcribe_client = boto3.client("transcribe", region_name=os.environ.get("AWS_REGION"))
            words = asr.transcribe_manifest(
                video_id, manifest, transcribe_client, bucket=bucket or s3_utils.DEFAULT_BUCKET, s3_client=s3_client
            )
        raw_utts, checkpoints = asr.segment(asr.assign_speakers(words))
        log_stage(logger, video_id, "TRANSCRIBED", elapsed_ms=(time.perf_counter() - t0) * 1000,
                  words=len(words), utterances=len(raw_utts))

        t0 = time.perf_counter()
        status("DISCOURSE", utterance_count=len(raw_utts))
        state = RecipeState(checkpoints=checkpoints)
        primary, fallback = models or agent.llm_models()
        utterances = agent.process(raw_utts, state, primary, fallback, new_agent=new_agent, video_id=video_id)

        # utterances.json first: recipe_state.json is the "done" marker for idempotency.
        s3_utils.write_json([u.model_dump() for u in utterances], utt_uri, client=s3_client)
        state_doc = state.model_dump()
        s3_utils.write_json(state_doc, state_uri, client=s3_client)
        status(
            "STATE_DONE",
            utterance_count=len(utterances),
            step_count=len(state.steps_ordered),
            llm_fallbacks=sum(e.op == "llm_fallback" for e in state.audit_log),
        )
        log_stage(logger, video_id, "STATE_DONE", elapsed_ms=(time.perf_counter() - t0) * 1000)
        return state_doc
    except Exception as exc:
        log_stage(logger, video_id, "FAILED", error=str(exc))
        try:
            s3_utils.update_status(video_id, "FAILED", error=f"layer2: {exc}", bucket=bucket, client=s3_client)
        except Exception:
            pass
        raise
