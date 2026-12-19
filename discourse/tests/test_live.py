"""Live tests against real Bedrock / Transcribe. Skipped unless RUN_LIVE_AWS=1.

  RUN_LIVE_AWS=1 AWS_REGION=... BEDROCK_MODEL_ID=... [BEDROCK_FALLBACK_MODEL_ID=...] \
  [LIVE_VIDEO_ID=vid_xxx  # a video whose manifest.json is already in S3] \
  .venv/bin/python -m pytest -q discourse/tests/test_live.py -s
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from discourse import agent
from discourse.schemas import RecipeState

pytestmark = pytest.mark.skipif(os.environ.get("RUN_LIVE_AWS") != "1", reason="set RUN_LIVE_AWS=1")

MOCK_UTTS = Path(__file__).resolve().parents[2] / "mocks" / "utterances.json"


def test_live_bedrock_handles_p0_edge_cases():
    """Real model on the golden mock transcript: the four routing edge cases must hold."""
    raw = [
        {k: u[k] for k in ("utt_id", "start_ms", "end_ms", "speaker", "background_voice", "raw_text")}
        for u in json.loads(MOCK_UTTS.read_text())
    ]
    state = RecipeState()
    primary, fallback = agent.bedrock_models()
    utts = agent.process(raw, state, primary, fallback)
    print(json.dumps(state.model_dump(), indent=2, ensure_ascii=False))

    assert not [e for e in state.audit_log if e.op == "llm_fallback"], "model calls failed"
    assert {p.utt_id for p in state.prep_before} == {"u_005"}                       # late prep
    assert state.warnings_never and not [i for i in state.ingredients if "water" in i.name.lower()]
    ghee = [i for i in state.ingredients if "ghee" in i.name.lower()]
    assert ghee and ghee[-1].value in ("1", "1.0")                                  # backtrack
    assert "u_003" in {t.utt_id for t in state.tangents_ignored}                    # wedding story
    assert "u_019" in {t.utt_id for t in state.suggestions_tips}                    # optional garnish
    assert "vague_qty" in next(u for u in utts if u.utt_id == "u_014").triggers


@pytest.mark.skipif(not os.environ.get("LIVE_VIDEO_ID"), reason="set LIVE_VIDEO_ID")
def test_live_pipeline_on_uploaded_video():
    from discourse import pipeline
    from services import s3_utils

    vid = os.environ["LIVE_VIDEO_ID"]
    manifest = s3_utils.read_json(s3_utils.build_s3_uri(f"artifacts/{vid}/manifest.json"))
    state = pipeline.run(vid, manifest)
    if state is None:
        state = s3_utils.read_json(s3_utils.build_s3_uri(f"artifacts/{vid}/recipe_state.json"))
    RecipeState.model_validate(state)
    utts = s3_utils.read_json(s3_utils.build_s3_uri(f"artifacts/{vid}/utterances.json"))
    starts = [u["start_ms"] for u in utts]
    assert utts and starts == sorted(starts)
    print(f"{len(utts)} utterances, {len(state['steps_ordered'])} steps")
