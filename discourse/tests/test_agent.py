"""D-02/D-03 through the real Strands agent loop with a scripted model."""

from __future__ import annotations

from discourse import agent
from discourse.schemas import RecipeState
from discourse.tests.scripted_model import ScriptedModel

RAW = [
    {"utt_id": "u_001", "start_ms": 1000, "end_ms": 4000, "speaker": "spk_0", "background_voice": False,
     "raw_text": "आज गाजर का हलवा बनाएंगे"},
    {"utt_id": "u_002", "start_ms": 5000, "end_ms": 9000, "speaker": "spk_0", "background_voice": False,
     "raw_text": "ab do chammach ghee daalo"},
    {"utt_id": "u_003", "start_ms": 9500, "end_ms": 11000, "speaker": "spk_0", "background_voice": False,
     "raw_text": "nahi nahi do nahi ek chammach"},
    {"utt_id": "u_004", "start_ms": 12000, "end_ms": 13000, "speaker": "spk_0_1", "background_voice": True,
     "raw_text": "mummy chai banegi kya"},
    {"utt_id": "u_005", "start_ms": 14000, "end_ms": 17000, "speaker": "spk_0", "background_voice": False,
     "raw_text": "paani bilkul mat daalna isme"},
    {"utt_id": "u_006", "start_ms": 18000, "end_ms": 21000, "speaker": "spk_0", "background_voice": False,
     "raw_text": "gajar pehle se ghis ke rakh lena"},
]


def _discourse_reply(dish="Gajar ka Halwa", skip=()):
    utts = [
        {"utt_id": u["utt_id"], "clean_text": u["raw_text"], "resolved_text": f"EN {u['utt_id']}",
         "english_gloss": "", "fillers_removed": [], "triggers": ["bogus", "deictic"] if u["utt_id"] == "u_005" else []}
        for u in RAW if not u["background_voice"] and u["utt_id"] not in skip
    ]
    return [("DiscourseBatch", {"dish": dish, "utterances": utts})]


ROUTE_CALLS = [
    ("add_active_step", {"utt_id": "u_002", "text": "Add ghee to the kadhai."}),
    ("add_ingredient", {"utt_id": "u_002", "name": "Ghee", "value": "2", "unit": "tbsp"}),
    ("update_or_delete_node", {"utt_id": "u_003", "node_id": "ing_01", "field": "value", "new": "1"}),
    ("add_warning", {"utt_id": "u_005", "text": "Never add water.", "blocked_nouns": ["water"]}),
    ("add_ingredient", {"utt_id": "u_005", "name": "Water"}),
    ("add_prep_step", {"utt_id": "u_006", "text": "Grate the carrots beforehand."}),
    ("add_tangent", {"utt_id": "u_999", "text": "bad id"}),  # model mistake -> tool error, not a crash
]


def test_done_criteria_through_real_strands_loop():
    model = ScriptedModel([_discourse_reply(), ROUTE_CALLS, [(None, "done")]])
    state = RecipeState()
    utts = agent.process(RAW, state, model)

    assert state.recipe_title == "Gajar ka Halwa" and state.active_topic == "gajar_ka_halwa"
    assert [p.text for p in state.prep_before] == ["Grate the carrots beforehand."]
    assert [(i.name, i.value) for i in state.ingredients] == [("Ghee", "1")]
    upd = [e for e in state.audit_log if e.op == "update"]
    assert (upd[0].old, upd[0].new) == ("2", "1")
    assert any(e.op == "blocked" for e in state.audit_log)
    assert state.prep_before[0].timestamp_ms == 18000  # real utterance time, not model-supplied

    by_id = {u.utt_id: u for u in utts}
    assert [u.utt_id for u in utts] == [u["utt_id"] for u in RAW]
    assert by_id["u_004"].clean_text == "mummy chai banegi kya"  # background: never sent to LLM
    assert by_id["u_005"].triggers == ["deictic"]  # 'bogus' dropped, regex agrees
    assert "u_004" not in str(model.prompts)


def test_model_skipping_an_utterance_falls_back_for_that_one_only():
    model = ScriptedModel([_discourse_reply(skip={"u_006"}), [(None, "nothing to do")]])
    utts = agent.process(RAW, RecipeState(), model)
    by_id = {u.utt_id: u for u in utts}
    assert by_id["u_002"].resolved_text == "EN u_002"
    assert by_id["u_006"].resolved_text == "" and by_id["u_006"].clean_text == RAW[5]["raw_text"]


def test_routing_failure_rolls_back_partial_calls_then_uses_fallback_model():
    boom = RuntimeError("ThrottlingException")
    primary = ScriptedModel([_discourse_reply(), [ROUTE_CALLS[0]], boom, boom])
    fallback = ScriptedModel([ROUTE_CALLS[:2], [(None, "done")]])
    state = RecipeState()
    agent.process(RAW, state, primary, fallback)
    # the first attempt's half-applied step was rolled back: exactly one step, one ingredient
    assert len(state.steps_ordered) == 1 and len(state.ingredients) == 1


def test_everything_down_degrades_deterministically():
    boom = RuntimeError("model down")
    state = RecipeState()
    utts = agent.process(RAW, state, ScriptedModel([boom] * 4))
    assert all(u.clean_text for u in utts)
    assert [e.op for e in state.audit_log if e.op == "llm_fallback"] == ["llm_fallback", "llm_fallback"]
    assert {s.utt_id for s in state.steps_ordered} >= {"u_002"}  # 'ghee', 'chammach' are cooking words


def test_regex_triggers():
    assert agent.regex_triggers("thoda sa elaichi isme daalo") == ["vague_qty", "deictic"]
    assert agent.regex_triggers("jab tak golden na ho") == ["visual_cue"]
    assert agent.regex_triggers("ek kilo gajar") == []
