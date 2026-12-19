"""End-to-end Layer 2/3 offline: moto S3 (real S3 API emulator) + Transcribe Stubber
(validated against the real API model) + real Strands loop with a scripted LLM."""

from __future__ import annotations

import json

import boto3
import pytest
from botocore.stub import ANY, Stubber
from moto import mock_aws

from discourse import pipeline
from discourse.schemas import RecipeState, Utterance
from discourse.tests.scripted_model import ScriptedModel
from services import s3_utils

BUCKET = "andaaz-test"
VID = "vid_e2e"
MANIFEST = {
    "video_id": VID,
    "chunks": [
        {"idx": 0, "start_ms": 0, "end_ms": 60_000, "audio_s3": f"s3://{BUCKET}/audio/{VID}/chunk_00.wav"},
        {"idx": 1, "start_ms": 30_000, "end_ms": 80_000, "audio_s3": f"s3://{BUCKET}/audio/{VID}/chunk_01.wav"},
    ],
}


def _items(words):
    return {"results": {"items": [
        {"id": i, "start_time": str(s), "end_time": str(e), "speaker_label": spk,
         "alternatives": [{"confidence": "0.9", "content": t}], "type": "pronunciation"}
        for i, (t, s, e, spk) in enumerate(words)
    ]}}


# chunk 0: cook adds ghee and corrects herself; "ghee" at 44 s is in the overlap (midpoint 45 s)
CHUNK0 = _items([("do", 5, 5.3, "spk_0"), ("chammach", 5.4, 5.9, "spk_0"), ("key", 6, 6.3, "spk_0"),
                 ("daalo.", 6.4, 6.8, "spk_0"), ("nahi", 8, 8.3, "spk_0"), ("ek", 8.4, 8.6, "spk_0"),
                 ("chammach.", 8.7, 9.2, "spk_0"), ("ghee", 44, 44.4, "spk_0")])
# chunk 1 also hears "ghee" (30 + 14 s) -> must be deduped; Transcribe calls the cook spk_1 here
CHUNK1 = _items([("ghee", 14, 14.4, "spk_1"), ("paani", 20, 20.4, "spk_1"), ("mat", 20.5, 20.7, "spk_1"),
                 ("daalna.", 20.8, 21.3, "spk_1"), ("chai", 25, 25.3, "spk_0")])


@pytest.fixture
def aws(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "x")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "x")
    with mock_aws():
        s3 = boto3.client("s3", region_name="ap-south-1")
        s3.create_bucket(Bucket=BUCKET, CreateBucketConfiguration={"LocationConstraint": "ap-south-1"})
        for i, doc in enumerate([CHUNK0, CHUNK1]):
            s3.put_object(Bucket=BUCKET, Key=f"artifacts/{VID}/transcribe/chunk_{i:02d}.json", Body=json.dumps(doc))
        tr = boto3.client("transcribe", region_name="ap-south-1")
        stub = Stubber(tr)
        for lang in ("hi-IN", "en-IN"):
            stub.add_response("get_vocabulary", {"VocabularyState": "READY"}, {"VocabularyName": f"andaaz-{lang}"})
        for lang in ("hi-IN", "en-IN"):
            stub.add_response("get_vocabulary", {"VocabularyState": "READY"}, {"VocabularyName": f"andaaz-{lang}"})
        for i in range(2):
            stub.add_client_error("get_transcription_job", "NotFoundException")
            stub.add_response("start_transcription_job", {"TranscriptionJob": {}}, {
                "TranscriptionJobName": f"andaaz-{VID}-c{i:02d}", "Media": ANY, "MediaFormat": "wav",
                "MediaSampleRateHertz": 16000, "IdentifyMultipleLanguages": True, "LanguageOptions": ANY,
                "OutputBucketName": BUCKET, "OutputKey": f"artifacts/{VID}/transcribe/chunk_{i:02d}.json",
                "Settings": ANY, "LanguageIdSettings": ANY,
            })
        for _ in range(2):
            stub.add_response("get_transcription_job", {"TranscriptionJob": {"TranscriptionJobStatus": "COMPLETED"}})
        stub.activate()
        yield s3, tr
        stub.assert_no_pending_responses()


def test_pipeline_end_to_end(aws):
    s3, tr = aws

    def discourse_reply(prompt_utts):
        return [("DiscourseBatch", {"dish": "Gajar ka Halwa", "utterances": [
            {"utt_id": u, "clean_text": t, "resolved_text": t, "english_gloss": t} for u, t in prompt_utts]})]

    model = ScriptedModel([
        discourse_reply([("u_001", "do chammach ghee daalo"), ("u_002", "nahi ek chammach"),
                         ("u_003", "ghee"), ("u_004", "paani mat daalna")]),
        [("add_ingredient", {"utt_id": "u_001", "name": "Ghee", "value": "2", "unit": "tbsp"}),
         ("update_or_delete_node", {"utt_id": "u_002", "node_id": "ing_01", "field": "value", "new": "1"}),
         ("add_warning", {"utt_id": "u_004", "text": "Never add water.", "blocked_nouns": ["water"]})],
        [(None, "done")],
    ])
    state = pipeline.run(VID, MANIFEST, bucket=BUCKET, s3_client=s3, transcribe_client=tr, models=(model, None))

    utts = [Utterance.model_validate(u) for u in s3_utils.read_json(f"s3://{BUCKET}/artifacts/{VID}/utterances.json", client=s3)]
    texts = [u.raw_text for u in utts]
    assert texts == ["do chammach ghee daalo.", "nahi ek chammach.", "ghee", "paani mat daalna.", "chai"]
    assert sum(t.count("ghee") for t in texts) == 2  # overlap duplicate removed
    assert [u.start_ms for u in utts] == sorted(u.start_ms for u in utts)
    assert utts[3].start_ms == 50_000 and utts[3].speaker == "spk_0"  # chunk offset + per-chunk cook
    assert utts[4].background_voice is True

    saved = RecipeState.model_validate(state)
    assert saved.recipe_title == "Gajar ka Halwa"
    assert [(i.name, i.value) for i in saved.ingredients] == [("Ghee", "1")]
    assert [c.gap_ms for c in saved.checkpoints] == [34_800]  # cook silent 9.2 s -> 44 s
    status = s3_utils.read_json(f"s3://{BUCKET}/artifacts/{VID}/status.json", client=s3)
    assert status["stage"] == "STATE_DONE" and status["detail"]["llm_fallbacks"] == 0

    # rerun is a no-op
    assert pipeline.run(VID, MANIFEST, bucket=BUCKET, s3_client=s3, transcribe_client=tr, models=(model, None)) is None
