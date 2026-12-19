"""Offline tests for D-01/D-04 using hand-made Transcribe JSON (replace with a real one in Phase 7)."""

from __future__ import annotations

from discourse import asr


def _doc(words: list[tuple]) -> dict:
    """words: (text, start_s, end_s, speaker) or (punct,) tuples -> Transcribe-shaped JSON."""
    items = []
    for w in words:
        # Shape copied from the AWS diarization batch output example: punctuation items carry
        # speaker_label but no times; no per-item language_code is documented.
        if len(w) == 1:
            items.append({"id": len(items), "speaker_label": items[-1]["speaker_label"],
                          "alternatives": [{"confidence": "0.0", "content": w[0]}], "type": "punctuation"})
        else:
            text, s, e, spk = w
            items.append(
                {
                    "id": len(items),
                    "start_time": str(s),
                    "speaker_label": spk,
                    "end_time": str(e),
                    "alternatives": [{"confidence": "0.98", "content": text}],
                    "type": "pronunciation",
                }
            )
    return {"results": {"items": items}}


CHUNKS = [
    {"idx": 0, "start_ms": 0, "end_ms": 60_000},
    {"idx": 1, "start_ms": 30_000, "end_ms": 90_000},
]


def test_parse_offsets_and_punctuation():
    words = asr.parse_transcript(_doc([("ghee", 1.0, 1.4, "spk_0"), (",",), ("daalo", 1.5, 1.9, "spk_0")]), CHUNKS[1])
    assert [w["text"] for w in words] == ["ghee,", "daalo"]
    assert words[0]["start_ms"] == 31_000 and words[0]["chunk"] == 1


def test_parse_tolerates_missing_speaker_and_language():
    doc = {"results": {"items": [{"type": "pronunciation", "start_time": "0.1", "end_time": "0.2",
                                  "alternatives": [{"content": "haan"}]}]}}
    w = asr.parse_transcript(doc, CHUNKS[0])[0]
    assert w["speaker"] == "spk_0" and w["lang"] == ""


def test_dedupe_overlap_no_duplicates_and_monotonic():
    # Same phrase heard by both chunks inside the 30-60 s overlap (midpoint 45 s).
    c0 = asr.parse_transcript(_doc([("a", 10, 11, "spk_0"), ("b", 44, 44.5, "spk_0"), ("c", 46, 46.5, "spk_0")]), CHUNKS[0])
    c1 = asr.parse_transcript(_doc([("b", 14, 14.5, "spk_0"), ("c", 16, 16.5, "spk_0"), ("d", 50, 51, "spk_0")]), CHUNKS[1])
    words = asr.dedupe([c0, c1], CHUNKS)
    assert [w["text"] for w in words] == ["a", "b", "c", "d"]
    assert [w["chunk"] for w in words] == [0, 0, 1, 1]
    starts = [w["start_ms"] for w in words]
    assert starts == sorted(starts)


def test_normalize_fixes_and_guards():
    def norm(text):
        return " ".join(w["text"] for w in asr.normalize([{"text": t} for t in text.split()]))

    assert norm("ek chammach key daalo") == "ek chammach ghee daalo"
    assert norm("the key is patience") == "the key is patience"
    assert norm("elachi daalo,") == "elaichi daalo,"
    assert norm("koya.") == "khoya."
    assert norm("need the atta well") == "knead the atta well"


def _w(text, s, e, spk="spk_0", chunk=0):
    return {"text": text, "start_ms": s, "end_ms": e, "speaker": spk, "chunk": chunk}


def test_assign_speakers_picks_cook_per_chunk():
    words = asr.assign_speakers([
        _w("ghee", 0, 1, "spk_0"), _w("chai", 2, 3, "spk_1"),
        # in chunk 1 Transcribe calls the cook spk_1
        _w("chai", 4, 5, "spk_0", 1), _w("gajar", 6, 7, "spk_1", 1), _w("elaichi", 8, 9, "spk_1", 1),
    ])
    assert [(w["speaker_id"], w["background_voice"]) for w in words] == [
        ("spk_0", False), ("spk_0_1", True), ("spk_1_0", True), ("spk_0", False), ("spk_0", False)
    ]


def test_assign_speakers_keeps_split_chef_label():
    """Real video: diarization gave the chef's intro its own label. A label that says any
    culinary word stays with the cook; only non-cooking chatter is background."""
    words = asr.assign_speakers([
        _w("gajar", 0, 1, "spk_0"), _w("ghee", 2, 3, "spk_0"),
        _w("wedding", 4, 5, "spk_1"), _w("halwa", 6, 7, "spk_1"),
        _w("cricket", 8, 9, "spk_2"),
    ])
    assert [w["background_voice"] for w in words] == [False, False, False, False, True]
    assert {w["speaker_id"] for w in words[:4]} == {"spk_0"}


def test_segment_boundaries_and_checkpoints():
    words = asr.assign_speakers([
        _w("ghee", 0, 500), _w("daalo.", 600, 1000),          # sentence end
        _w("gajar", 1200, 1600), _w("chalao", 4000, 4400),    # 2.4 s gap: same utterance
        _w("chai?", 4600, 5000, "spk_1"),                     # speaker change
        _w("elaichi", 13000, 13500),                          # 8 s cook gap: break + checkpoint
    ])
    utts, cps = asr.segment(words)
    assert [u["raw_text"] for u in utts] == ["ghee daalo.", "gajar chalao", "chai?", "elaichi"]
    assert [u["utt_id"] for u in utts] == ["u_001", "u_002", "u_003", "u_004"]
    assert utts[2]["background_voice"] is True
    assert [(c.ms, c.gap_ms) for c in cps] == [(4400, 8600)]
