"""Layer 2 ASR (D-01, D-04): Amazon Transcribe batch jobs -> deduped, normalized words -> utterances.

Pure functions (parse, dedupe, normalize, segment, assign_speakers) are tested offline
with fake Transcribe JSON. Only ensure_vocabularies / run_jobs touch AWS.
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

from services import s3_utils
from services.logging_utils import get_logger, log_stage
from discourse.schemas import Checkpoint

logger = get_logger("andaaz_se.asr")

LANGS = ("hi-IN", "en-IN")
VOCAB_DIR = Path(__file__).parent / "vocab"

# Unambiguous misspellings Transcribe produces for culinary words.
FIXES = {
    "koya": "khoya", "khoa": "khoya", "mava": "mawa", "kadai": "kadhai", "karahi": "kadhai",
    "elachi": "elaichi", "ilaichi": "elaichi", "bhuna": "bhunna", "tarka": "tadka",
    "chuttki": "chutki", "andaz": "andaaz",
}
# Context-guarded fixes: only applied when a neighbour (±2 words) is in the context set.
CONTEXT_FIXES = {
    "key": ("ghee", {"spoon", "spoons", "chammach", "chamach", "tbsp", "tsp", "melt", "pighla", "pighlao", "desi"}),
    "need": ("knead", {"dough", "atta", "aata", "flour", "maida"}),
}
_SENT_END = (".", "?", "!", "।")


def _vocab_words() -> set[str]:
    words: set[str] = set()
    for lang in LANGS:
        for line in (VOCAB_DIR / f"{lang}.txt").read_text(encoding="utf-8").split():
            words |= set(line.lower().split("-"))
    return words | set(FIXES.values()) | {"daal", "daalo", "dalo", "pakao", "chalao", "aanch", "flame", "garam"}


CULINARY = _vocab_words()


# ---------------------------------------------------------------- AWS: vocabularies + jobs


def vocab_name(lang: str) -> str:
    return f"{os.environ.get('TRANSCRIBE_VOCAB_PREFIX', 'andaaz')}-{lang}"


def ensure_vocabularies(client: Any, wait_s: int = 300, poll_s: float = 10.0) -> dict[str, str]:
    """Create the custom vocabularies if missing; return {lang: name} for the READY ones.

    A vocabulary that fails or is still PENDING after wait_s is skipped: transcription
    still runs, just without that language's boost.
    """
    names = {lang: vocab_name(lang) for lang in LANGS}
    for lang, name in names.items():
        try:
            client.get_vocabulary(VocabularyName=name)
        except (client.exceptions.NotFoundException, client.exceptions.BadRequestException):
            # AWS has returned both codes for a missing vocabulary.
            phrases = (VOCAB_DIR / f"{lang}.txt").read_text(encoding="utf-8").split()
            client.create_vocabulary(VocabularyName=name, LanguageCode=lang, Phrases=phrases)

    ready: dict[str, str] = {}
    deadline = time.monotonic() + wait_s
    pending = dict(names)
    while pending:
        for lang, name in list(pending.items()):
            state = client.get_vocabulary(VocabularyName=name)["VocabularyState"]
            if state == "READY":
                ready[lang] = name
            if state != "PENDING":
                pending.pop(lang)
        if not pending or time.monotonic() > deadline:
            break
        time.sleep(poll_s)
    return ready


def job_name(video_id: str, idx: int) -> str:
    return f"andaaz-{video_id}-c{idx:02d}"


def start_job(
    client: Any,
    video_id: str,
    chunk: dict[str, Any],
    bucket: str,
    vocabs: dict[str, str],
) -> str:
    """Start (or reuse) the Transcribe job for one manifest chunk. Idempotent across reruns."""
    name = job_name(video_id, int(chunk["idx"]))
    try:
        status = client.get_transcription_job(TranscriptionJobName=name)["TranscriptionJob"][
            "TranscriptionJobStatus"
        ]
        if status != "FAILED":
            return name
        client.delete_transcription_job(TranscriptionJobName=name)
    except (client.exceptions.NotFoundException, client.exceptions.BadRequestException):
        pass  # job does not exist yet (AWS has used both codes for "not found")

    kwargs: dict[str, Any] = {
        "TranscriptionJobName": name,
        "Media": {"MediaFileUri": chunk["audio_s3"]},
        "MediaFormat": "wav",
        "MediaSampleRateHertz": 16000,
        "IdentifyMultipleLanguages": True,
        "LanguageOptions": list(LANGS),
        "OutputBucketName": bucket,
        "OutputKey": f"artifacts/{video_id}/transcribe/chunk_{int(chunk['idx']):02d}.json",
    }
    if os.environ.get("TRANSCRIBE_DIARIZATION", "1") != "0":
        kwargs["Settings"] = {"ShowSpeakerLabels": True, "MaxSpeakerLabels": 4}
    if vocabs:
        kwargs["LanguageIdSettings"] = {lang: {"VocabularyName": n} for lang, n in vocabs.items()}
    client.start_transcription_job(**kwargs)
    return name


def wait_jobs(client: Any, names: list[str], timeout_s: int = 1200, poll_s: float = 10.0) -> dict[str, str]:
    """Wait for every job to finish. Returns {name: failure_reason} for FAILED jobs.

    A single chunk can legitimately fail (e.g. language identification on a near-silent
    tail chunk), so failures are reported, not raised. Timeout still raises.
    """
    pending = set(names)
    failed: dict[str, str] = {}
    deadline = time.monotonic() + timeout_s
    while pending:
        for name in [n for n in names if n in pending]:  # stable order
            job = client.get_transcription_job(TranscriptionJobName=name)["TranscriptionJob"]
            status = job["TranscriptionJobStatus"]
            if status == "COMPLETED":
                pending.discard(name)
            elif status == "FAILED":
                failed[name] = job.get("FailureReason", "unknown")
                pending.discard(name)
        if not pending:
            return failed
        if time.monotonic() > deadline:
            raise TimeoutError(f"Transcribe jobs still running after {timeout_s}s: {sorted(pending)}")
        time.sleep(poll_s)
    return failed


def transcribe_manifest(
    video_id: str,
    manifest: dict[str, Any],
    transcribe_client: Any,
    bucket: str | None = None,
    s3_client: Any = None,
) -> list[dict[str, Any]]:
    """Run D-01 end to end and return deduped, normalized absolute-time words."""
    bucket = bucket or s3_utils.DEFAULT_BUCKET
    vocabs = ensure_vocabularies(transcribe_client)
    chunks = sorted(manifest["chunks"], key=lambda c: int(c["idx"]))
    names = [start_job(transcribe_client, video_id, c, bucket, vocabs) for c in chunks]
    failed = wait_jobs(transcribe_client, names)
    if len(failed) == len(names):
        raise RuntimeError(f"All Transcribe jobs failed: {failed}")
    for name, reason in failed.items():
        log_stage(logger, video_id, "TRANSCRIBE_CHUNK_FAILED", job=name, reason=reason)

    per_chunk = []
    for c, name in zip(chunks, names):
        if name in failed:
            per_chunk.append([])  # chunk lost; neighbours' overlap still covers 15 s of each edge
            continue
        uri = s3_utils.build_s3_uri(
            f"artifacts/{video_id}/transcribe/chunk_{int(c['idx']):02d}.json", bucket=bucket
        )
        per_chunk.append(parse_transcript(s3_utils.read_json(uri, client=s3_client), c))
    return normalize(dedupe(per_chunk, chunks))


# ---------------------------------------------------------------- pure: parse / dedupe / normalize


def parse_transcript(doc: dict[str, Any], chunk: dict[str, Any]) -> list[dict[str, Any]]:
    """Transcribe JSON -> words with absolute ms. Punctuation is glued to the previous word.

    Tolerates missing speaker_label / language_code (diarization off, or not returned
    with multi-language identification).
    """
    offset = int(chunk["start_ms"])
    idx = int(chunk["idx"])
    words: list[dict[str, Any]] = []
    for item in doc.get("results", {}).get("items", []):
        content = item["alternatives"][0]["content"]
        if item.get("type") == "punctuation":
            if words:
                words[-1]["text"] += content
            continue
        words.append(
            {
                "text": content,
                "start_ms": offset + round(float(item["start_time"]) * 1000),
                "end_ms": offset + round(float(item["end_time"]) * 1000),
                "speaker": item.get("speaker_label") or "spk_0",
                "lang": item.get("language_code") or "",
                "chunk": idx,
            }
        )
    return words


def dedupe(per_chunk: list[list[dict[str, Any]]], chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Midpoint cut on each 30 s overlap: chunk i owns words before the midpoint, chunk i+1 after."""
    out: list[dict[str, Any]] = []
    for i, words in enumerate(per_chunk):
        lo = float("-inf")
        hi = float("inf")
        if i > 0:
            lo = (int(chunks[i]["start_ms"]) + int(chunks[i - 1]["end_ms"])) / 2
        if i + 1 < len(chunks):
            hi = (int(chunks[i + 1]["start_ms"]) + int(chunks[i]["end_ms"])) / 2
        out += [w for w in words if lo <= w["start_ms"] < hi]
    out.sort(key=lambda w: w["start_ms"])
    return out


def _bare(text: str) -> tuple[str, str]:
    """Split trailing punctuation: 'ghee,' -> ('ghee', ',')."""
    m = re.match(r"^(.*?)([^\w]*)$", text)
    return (m.group(1), m.group(2)) if m else (text, "")


def normalize(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    bare = [_bare(w["text"])[0].lower() for w in words]
    for i, w in enumerate(words):
        core, tail = _bare(w["text"])
        low = core.lower()
        new = FIXES.get(low)
        if new is None and low in CONTEXT_FIXES:
            target, ctx = CONTEXT_FIXES[low]
            if ctx & set(bare[max(0, i - 2) : i] + bare[i + 1 : i + 3]):
                new = target
        if new:
            w["text"] = new + tail
    return words


# ---------------------------------------------------------------- pure: speakers + segmentation


def assign_speakers(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Speaker labels reset per chunk, so pick the cook per chunk: most culinary-vocab hits
    (tie: most words) -> 'spk_0'. Other speakers are background only if they never say a
    culinary word: diarization often splits one chef into two labels (intro vs. cooking voice),
    and dropping the chef's own lines is worse than keeping a helper's cooking remark.

    ponytail: per-chunk vocab heuristic; switch to voice embeddings if a second cook talks a lot.
    """
    by_chunk: dict[int, dict[str, list[int]]] = {}
    for w in words:
        stats = by_chunk.setdefault(w["chunk"], {}).setdefault(w["speaker"], [0, 0])
        stats[0] += _bare(w["text"])[0].lower() in CULINARY
        stats[1] += 1
    cook = {c: max(s, key=lambda k: (s[k][0], s[k][1])) for c, s in by_chunk.items()}
    for w in words:
        if w["speaker"] == cook[w["chunk"]] or by_chunk[w["chunk"]][w["speaker"]][0] > 0:
            w["speaker_id"], w["background_voice"] = "spk_0", False
        else:
            w["speaker_id"] = f"spk_{w['chunk']}_{w['speaker'].removeprefix('spk_')}"
            w["background_voice"] = True
    return words


def segment(
    words: list[dict[str, Any]],
    merge_gap_ms: int = 5000,
    max_len_ms: int = 15000,
    checkpoint_gap_ms: int = 6000,
) -> tuple[list[dict[str, Any]], list[Checkpoint]]:
    """Group words into utterances and find cook pauses > checkpoint_gap_ms (D-04).

    New utterance on: speaker change, gap >= merge_gap_ms, sentence end, or max_len_ms.
    """
    utts: list[dict[str, Any]] = []
    cur: list[dict[str, Any]] = []

    def flush() -> None:
        if cur:
            utts.append(
                {
                    "utt_id": f"u_{len(utts) + 1:03d}",
                    "start_ms": cur[0]["start_ms"],
                    "end_ms": cur[-1]["end_ms"],
                    "speaker": cur[0]["speaker_id"],
                    "background_voice": cur[0]["background_voice"],
                    "raw_text": " ".join(w["text"] for w in cur),
                }
            )
            cur.clear()

    for w in words:
        if cur and (
            w["speaker_id"] != cur[-1]["speaker_id"]
            or w["start_ms"] - cur[-1]["end_ms"] >= merge_gap_ms
            or cur[-1]["text"].endswith(_SENT_END)
            or w["end_ms"] - cur[0]["start_ms"] > max_len_ms
        ):
            flush()
        cur.append(w)
    flush()

    cook = [w for w in words if not w["background_voice"]]
    checkpoints = [
        Checkpoint(ms=a["end_ms"], gap_ms=b["start_ms"] - a["end_ms"])
        for a, b in zip(cook, cook[1:])
        if b["start_ms"] - a["end_ms"] > checkpoint_gap_ms
    ]
    return utts, checkpoints
