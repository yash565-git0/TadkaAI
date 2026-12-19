"""Sarvam ASR backend: output parsing, S3 caching, and an opt-in live call.

Offline: moto S3 + a stand-in for the sarvamai job handle (the HTTP API itself cannot run
offline). Live: RUN_LIVE_SARVAM=1 SARVAM_API_KEY=... pytest discourse/tests/test_sarvam.py -s
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import boto3
import pytest
from moto import mock_aws

from discourse import sarvam_asr

BUCKET = "andaaz-test"
VID = "vid_sv"
CHUNKS = [
    {"idx": 0, "start_ms": 0, "end_ms": 60_000, "audio_s3": f"s3://{BUCKET}/audio/{VID}/chunk_00.wav"},
    {"idx": 1, "start_ms": 30_000, "end_ms": 80_000, "audio_s3": f"s3://{BUCKET}/audio/{VID}/chunk_01.wav"},
]


def _doc(words, entries=None):
    return {
        "request_id": "r",
        "transcript": " ".join(w[0] for w in words),
        "language_code": "hi-IN",
        "words": [{"text": t, "start": s, "end": e} for t, s, e in words],
        "diarized_transcript": {"entries": entries or []},
    }


def test_parse_output_offsets_speakers_and_null_times():
    doc = _doc(
        [("do", 1.0, 1.2), ("chammach", 1.3, 1.8), ("key", 2.0, 2.2), ("haan", None, None), ("chai", 9.0, 9.3)],
        entries=[
            {"speaker_id": "0", "transcript": "do chammach key haan", "start_time_seconds": 0.9, "end_time_seconds": 2.5},
            {"speaker_id": "1", "transcript": "chai", "start_time_seconds": 8.8, "end_time_seconds": 9.5},
        ],
    )
    words = sarvam_asr.parse_output(doc, CHUNKS[1])
    assert [w["text"] for w in words] == ["do", "chammach", "key haan", "chai"]
    assert words[0]["start_ms"] == 31_000 and words[-1]["end_ms"] == 39_300
    assert [w["speaker"] for w in words] == ["spk_0", "spk_0", "spk_0", "spk_1"]
    assert {w["chunk"] for w in words} == {1}


def test_parse_output_without_diarization_defaults_to_spk_0():
    words = sarvam_asr.parse_output(_doc([("ghee", 0.5, 0.9)]), CHUNKS[0])
    assert words[0]["speaker"] == "spk_0"


def test_keyterms_within_limit():
    terms = sarvam_asr.keyterms()
    assert 0 < len(terms) <= 50 and "garam masala" in terms


class _Job:
    """Same methods sarvamai's SpeechToTextJob exposes; returns canned outputs."""

    def __init__(self, outputs, calls):
        self.outputs, self.calls, self.files = outputs, calls, []

    def upload_files(self, file_paths, timeout=60.0):
        assert all(Path(p).is_file() for p in file_paths)
        self.files = [os.path.basename(p) for p in file_paths]

    def start(self):
        pass

    def wait_until_complete(self, poll_interval=5, timeout=600):
        pass

    def get_file_results(self):
        return {"successful": [{"file_name": f} for f in self.files if f in self.outputs],
                "failed": [{"file_name": f, "error_message": "bad audio"} for f in self.files if f not in self.outputs]}

    def download_outputs(self, output_dir):
        for f in self.files:
            if f in self.outputs:
                Path(output_dir, f + ".json").write_text(json.dumps(self.outputs[f]))
        return True


class _Client:
    def __init__(self, outputs):
        self.calls = []
        self.outputs = outputs
        self.speech_to_text_job = self

    def create_job(self, **kwargs):
        self.calls.append(kwargs)
        return _Job(self.outputs, self.calls)


@pytest.fixture
def s3(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "x")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "x")
    with mock_aws():
        c = boto3.client("s3", region_name="us-east-1")
        c.create_bucket(Bucket=BUCKET)
        for ch in CHUNKS:
            c.put_object(Bucket=BUCKET, Key=ch["audio_s3"].split(f"{BUCKET}/")[1], Body=b"RIFF")
        yield c


def test_transcribe_manifest_dedupes_caches_and_survives_a_failed_chunk(s3):
    outputs = {
        "chunk_00.wav": _doc([("ghee", 5.0, 5.4), ("ghee", 44.0, 44.4)]),
        "chunk_01.wav": _doc([("ghee", 14.0, 14.4), ("koya", 20.0, 20.4)]),
    }
    client = _Client(outputs)
    manifest = {"video_id": VID, "chunks": CHUNKS}
    words = sarvam_asr.transcribe_manifest(VID, manifest, bucket=BUCKET, s3_client=s3, sarvam_client=client)
    assert [(w["text"], w["start_ms"]) for w in words] == [("ghee", 5000), ("ghee", 44000), ("khoya", 50000)]
    call = client.calls[0]
    assert call["with_diarization"] and call["timestamp_granularity"] == "word" and call["model"] == "saaras:v4"

    # Rerun: both chunks come from the S3 cache, Sarvam is not called again.
    again = sarvam_asr.transcribe_manifest(VID, manifest, bucket=BUCKET, s3_client=s3, sarvam_client=client)
    assert again == words and len(client.calls) == 1

    # A failed chunk is skipped, not fatal.
    s3.delete_object(Bucket=BUCKET, Key=sarvam_asr.cache_key(VID, 1))
    partial = sarvam_asr.transcribe_manifest(
        VID, manifest, bucket=BUCKET, s3_client=s3, sarvam_client=_Client({"chunk_00.wav": outputs["chunk_00.wav"]})
    )
    assert [w["start_ms"] for w in partial] == [5000, 44000]


def test_transcribe_manifest_raises_when_every_chunk_fails(s3):
    with pytest.raises(RuntimeError, match="All Sarvam chunks failed"):
        sarvam_asr.transcribe_manifest(VID, {"chunks": CHUNKS}, bucket=BUCKET, s3_client=s3, sarvam_client=_Client({}))


@pytest.mark.skipif(os.environ.get("RUN_LIVE_SARVAM") != "1", reason="set RUN_LIVE_SARVAM=1")
def test_live_sarvam_batch(tmp_path):
    """Real Sarvam call on speech synthesized with the macOS Hindi voice."""
    if not shutil.which("say"):
        pytest.skip("needs macOS say")
    from sarvamai import SarvamAI

    aiff, wav = tmp_path / "s.aiff", tmp_path / "chunk_00.wav"
    subprocess.run(["say", "-v", "Lekha", "-o", str(aiff),
                    "पहले दो चम्मच घी डालो. फिर थोड़ा सा खोया डालो और धीमी आंच पर भूनो."], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(aiff), "-ac", "1", "-ar", "16000", str(wav)], check=True)
    res = sarvam_asr.run_job(SarvamAI(api_subscription_key=os.environ["SARVAM_API_KEY"]), [str(wav)], timeout_s=600)
    doc = res["chunk_00.wav"]
    print(json.dumps(doc, ensure_ascii=False, indent=1)[:3000])
    assert isinstance(doc, dict), doc
    words = sarvam_asr.parse_output(doc, {"idx": 0, "start_ms": 0})
    assert words and all(w["end_ms"] >= w["start_ms"] for w in words)
