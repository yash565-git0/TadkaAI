"""Sarvam batch speech-to-text backend for D-01 (ASR_BACKEND=sarvam).

Produces the same word dicts as asr.parse_transcript, so dedupe / normalize /
assign_speakers / segment are shared with the Transcribe backend.

Each chunk's raw Sarvam output is cached in S3 (artifacts/{vid}/sarvam/chunk_XX.json):
reruns never pay for the same audio twice.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

from discourse import asr
from services import s3_utils
from services.logging_utils import get_logger, log_stage

logger = get_logger("andaaz_se.sarvam_asr")

MAX_FILES_PER_JOB = 20  # Sarvam batch limit
MAX_KEYTERMS = 50  # Sarvam keyterms limit


def keyterms() -> list[str]:
    """Culinary words to bias recognition (same lists as the Transcribe vocabularies)."""
    terms: list[str] = []
    for lang in asr.LANGS:
        for line in (asr.VOCAB_DIR / f"{lang}.txt").read_text(encoding="utf-8").split():
            t = line.replace("-", " ")
            if t not in terms:
                terms.append(t)
    return terms[:MAX_KEYTERMS]


def cache_key(video_id: str, idx: int) -> str:
    return f"artifacts/{video_id}/sarvam/chunk_{idx:02d}.json"


def _speaker_at(entries: list[dict[str, Any]], t: float) -> str | None:
    """Speaker whose diarized span contains t; else the nearest span's speaker."""
    best, best_d = None, float("inf")
    for e in entries:
        s, en = e.get("start_time_seconds"), e.get("end_time_seconds")
        if s is None or en is None:
            continue
        d = 0.0 if s <= t <= en else min(abs(t - s), abs(t - en))
        if d < best_d:
            best, best_d = e.get("speaker_id"), d
    return None if best is None else str(best)


def parse_output(doc: dict[str, Any], chunk: dict[str, Any]) -> list[dict[str, Any]]:
    """Sarvam batch output (timestamp_granularity="word") -> words with absolute ms.

    Words with null times are glued onto the previous word (like Transcribe punctuation).
    Speaker comes from diarized_transcript.entries by time; missing diarization -> spk_0.
    """
    offset = int(chunk["start_ms"])
    idx = int(chunk["idx"])
    entries = (doc.get("diarized_transcript") or {}).get("entries") or []
    lang = doc.get("language_code") or ""
    words: list[dict[str, Any]] = []
    for w in doc.get("words") or []:
        text = (w.get("text") or "").strip()
        if not text:
            continue
        start, end = w.get("start"), w.get("end")
        if start is None or end is None:
            if words:
                words[-1]["text"] += " " + text
            continue
        spk = _speaker_at(entries, (float(start) + float(end)) / 2)
        words.append(
            {
                "text": text,
                "start_ms": offset + round(float(start) * 1000),
                "end_ms": offset + round(float(end) * 1000),
                "speaker": f"spk_{spk}" if spk is not None else "spk_0",
                "lang": lang,
                "chunk": idx,
            }
        )
    return words


def run_job(client: Any, wav_paths: list[str], timeout_s: int) -> dict[str, dict[str, Any] | str]:
    """One Sarvam batch job. Returns {basename: output_doc} or {basename: error string}."""
    import json

    job = client.speech_to_text_job.create_job(
        model=os.environ.get("SARVAM_MODEL", "saaras:v4"),
        mode=os.environ.get("SARVAM_MODE", "translit"),
        language_code=os.environ.get("SARVAM_LANGUAGE", "hi-IN"),
        with_diarization=True,
        timestamp_granularity="word",
        keyterms=keyterms(),
    )
    job.upload_files(file_paths=wav_paths, timeout=300.0)
    job.start()
    job.wait_until_complete(poll_interval=10, timeout=timeout_s)

    results: dict[str, dict[str, Any] | str] = {}
    for f in job.get_file_results()["failed"]:
        results[f["file_name"]] = f.get("error_message") or "failed"
    with tempfile.TemporaryDirectory() as out:
        job.download_outputs(output_dir=out)
        for p in Path(out).glob("*.json"):
            results[p.name.removesuffix(".json")] = json.loads(p.read_text(encoding="utf-8"))
    return results


def transcribe_manifest(
    video_id: str,
    manifest: dict[str, Any],
    bucket: str | None = None,
    s3_client: Any = None,
    sarvam_client: Any = None,
) -> list[dict[str, Any]]:
    """D-01 with Sarvam: returns deduped, normalized absolute-time words."""
    bucket = bucket or s3_utils.DEFAULT_BUCKET
    chunks = sorted(manifest["chunks"], key=lambda c: int(c["idx"]))
    docs: dict[int, dict[str, Any]] = {}
    todo = []
    for c in chunks:
        uri = s3_utils.build_s3_uri(cache_key(video_id, int(c["idx"])), bucket=bucket)
        if s3_utils.exists(uri, client=s3_client):
            docs[int(c["idx"])] = s3_utils.read_json(uri, client=s3_client)
        else:
            todo.append(c)

    if todo:
        if sarvam_client is None:
            from sarvamai import SarvamAI

            key = os.environ.get("SARVAM_API_KEY")
            if not key:
                raise RuntimeError("SARVAM_API_KEY is not set.")
            sarvam_client = SarvamAI(api_subscription_key=key)
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(0, len(todo), MAX_FILES_PER_JOB):
                batch = todo[i : i + MAX_FILES_PER_JOB]
                paths = {}
                for c in batch:
                    name = f"chunk_{int(c['idx']):02d}.wav"
                    paths[name] = s3_utils.download_file(c["audio_s3"], Path(tmp) / name, client=s3_client)
                # Audio minutes in this job x 2, at least 10 min.
                minutes = sum(int(c["end_ms"]) - int(c["start_ms"]) for c in batch) / 60000
                results = run_job(sarvam_client, list(paths.values()), timeout_s=max(600, int(minutes * 120)))
                for c in batch:
                    name = f"chunk_{int(c['idx']):02d}.wav"
                    res = results.get(name, "no output returned")
                    if isinstance(res, str):
                        log_stage(logger, video_id, "SARVAM_CHUNK_FAILED", chunk=int(c["idx"]), reason=res)
                        continue
                    uri = s3_utils.build_s3_uri(cache_key(video_id, int(c["idx"])), bucket=bucket)
                    s3_utils.write_json(res, uri, client=s3_client)
                    docs[int(c["idx"])] = res

    if not docs:
        raise RuntimeError("All Sarvam chunks failed.")
    per_chunk = [parse_output(docs[int(c["idx"])], c) if int(c["idx"]) in docs else [] for c in chunks]
    return asr.normalize(asr.dedupe(per_chunk, chunks))
