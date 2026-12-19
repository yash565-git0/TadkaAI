"""AWS-facing ASR code against botocore's Stubber.

Stubber validates every request against the real Transcribe API model, so wrong
parameter names, types or enum values fail here exactly as they would on AWS.
"""

from __future__ import annotations

import boto3
import pytest
from botocore.stub import ANY, Stubber

from discourse import asr


@pytest.fixture
def transcribe():
    client = boto3.client(
        "transcribe", region_name="ap-south-1", aws_access_key_id="x", aws_secret_access_key="x"
    )
    with Stubber(client) as stub:
        yield client, stub
        stub.assert_no_pending_responses()


def test_ensure_vocabularies_creates_missing_and_skips_failed(transcribe):
    client, stub = transcribe
    for lang in asr.LANGS:
        stub.add_client_error("get_vocabulary", "NotFoundException", expected_params={"VocabularyName": f"andaaz-{lang}"})
        stub.add_response(
            "create_vocabulary",
            {"VocabularyName": f"andaaz-{lang}", "VocabularyState": "PENDING"},
            {"VocabularyName": f"andaaz-{lang}", "LanguageCode": lang, "Phrases": ANY},
        )
    stub.add_response("get_vocabulary", {"VocabularyState": "FAILED", "FailureReason": "bad chars"}, {"VocabularyName": "andaaz-hi-IN"})
    stub.add_response("get_vocabulary", {"VocabularyState": "READY"}, {"VocabularyName": "andaaz-en-IN"})

    assert asr.ensure_vocabularies(client, poll_s=0) == {"en-IN": "andaaz-en-IN"}


def test_start_job_request_is_valid_and_idempotent(transcribe):
    client, stub = transcribe
    chunk = {"idx": 1, "start_ms": 570000, "end_ms": 1170000, "audio_s3": "s3://andaaz-se/audio/vid_001/chunk_01.wav"}
    stub.add_client_error("get_transcription_job", "BadRequestException")
    stub.add_response(
        "start_transcription_job",
        {"TranscriptionJob": {"TranscriptionJobName": "andaaz-vid_001-c01", "TranscriptionJobStatus": "IN_PROGRESS"}},
        {
            "TranscriptionJobName": "andaaz-vid_001-c01",
            "Media": {"MediaFileUri": chunk["audio_s3"]},
            "MediaFormat": "wav",
            "MediaSampleRateHertz": 16000,
            "IdentifyMultipleLanguages": True,
            "LanguageOptions": ["hi-IN", "en-IN"],
            "OutputBucketName": "andaaz-se",
            "OutputKey": "artifacts/vid_001/transcribe/chunk_01.json",
            "Settings": {"ShowSpeakerLabels": True, "MaxSpeakerLabels": 4},
            "LanguageIdSettings": {"en-IN": {"VocabularyName": "andaaz-en-IN"}},
        },
    )
    assert asr.start_job(client, "vid_001", chunk, "andaaz-se", {"en-IN": "andaaz-en-IN"}) == "andaaz-vid_001-c01"

    # Rerun: job already exists and is running -> reused, no second start.
    stub.add_response(
        "get_transcription_job",
        {"TranscriptionJob": {"TranscriptionJobName": "andaaz-vid_001-c01", "TranscriptionJobStatus": "IN_PROGRESS"}},
    )
    asr.start_job(client, "vid_001", chunk, "andaaz-se", {"en-IN": "andaaz-en-IN"})

    # Rerun after FAILED: old job deleted and restarted.
    stub.add_response(
        "get_transcription_job",
        {"TranscriptionJob": {"TranscriptionJobName": "andaaz-vid_001-c01", "TranscriptionJobStatus": "FAILED"}},
    )
    stub.add_response("delete_transcription_job", {}, {"TranscriptionJobName": "andaaz-vid_001-c01"})
    stub.add_response("start_transcription_job", {"TranscriptionJob": {}})
    asr.start_job(client, "vid_001", chunk, "andaaz-se", {})


def test_wait_jobs_reports_failed_chunk_without_raising(transcribe):
    client, stub = transcribe
    stub.add_response("get_transcription_job", {"TranscriptionJob": {"TranscriptionJobStatus": "COMPLETED"}})
    stub.add_response(
        "get_transcription_job",
        {"TranscriptionJob": {"TranscriptionJobStatus": "FAILED", "FailureReason": "language not identified"}},
    )
    assert asr.wait_jobs(client, ["a", "b"], poll_s=0) == {"b": "language not identified"}
