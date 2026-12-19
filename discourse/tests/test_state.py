"""D-03 done criteria: late prep goes first, water never becomes an ingredient, undo is diffed."""

from __future__ import annotations

from discourse import state as st
from discourse.schemas import RecipeState


def _done_criteria_state() -> RecipeState:
    s = RecipeState(recipe_title="Gajar ka Halwa", active_topic="gajar_ka_halwa")
    st.add_active_step(s, "u_010", 78400, "Add 2 tbsp ghee to the kadhai.")
    ghee = st.add_ingredient(s, "u_010", 78400, "Ghee", "2", "tbsp")
    # "nahi, do nahi ek chammach"
    st.update_or_delete_node(s, "u_010", 84100, ghee, "value", "1")
    # "paani mat daalna"
    st.add_warning(s, "u_011", 90000, "Never add water.", ["paani"])
    st.add_ingredient(s, "u_012", 95000, "water", "1", "cup")
    # Late prep, said after cooking started
    st.add_prep_step(s, "u_020", 200000, "Grate 1 kg carrots beforehand.")
    return s


def test_done_criteria():
    s = _done_criteria_state()

    assert [p.text for p in s.prep_before] == ["Grate 1 kg carrots beforehand."]
    assert not [i for i in s.ingredients if "water" in i.name.lower()]
    assert s.ingredients[0].value == "1"

    diff = [e for e in s.audit_log if e.op == "update"]
    assert len(diff) == 1 and (diff[0].old, diff[0].new, diff[0].field) == ("2", "1", "value")
    assert [e.op for e in s.audit_log if e.op == "blocked"] == ["blocked"]
    RecipeState.model_validate(s.model_dump())  # still a valid contract document


def test_warning_retroactively_removes_ingredient_and_synonyms_block():
    s = RecipeState()
    st.add_ingredient(s, "u_1", 1000, "Pani")  # mentioned, no quantity: likely a misroute
    st.add_warning(s, "u_2", 2000, "Paani mat daalna.", ["water"])
    assert s.ingredients == []
    assert s.audit_log[-1].op == "delete"
    assert st.add_ingredient(s, "u_3", 3000, "jal") is None
    assert st.add_ingredient(s, "u_4", 4000, "Watermelon") is not None  # word match, not substring


def test_timing_warning_does_not_delete_measured_ingredient():
    """Real video: 'cheeni late mat daalna' must not wipe '1/2 kilo cheeni'."""
    s = RecipeState()
    st.add_ingredient(s, "u_1", 1000, "cheeni", "1/2", "kilo")
    st.add_warning(s, "u_2", 2000, "Do not add sugar late", ["sugar"])
    assert [i.name for i in s.ingredients] == ["cheeni"]
    assert s.warnings_never[0].blocked_nouns == []
    assert any(e.op == "blocked" and e.old == ["sugar"] for e in s.audit_log)
    assert st.add_ingredient(s, "u_3", 3000, "sugar", "1", "tbsp") is not None


def test_warning_without_adding_verb_bans_nothing():
    """Real video: 'moti gajar mat lijiye' (don't take thick carrots) banned carrots."""
    s = RecipeState()
    st.add_warning(s, "u_1", 1000, "Do not take very thick carrots", ["carrots"], said="bahut zyada moti mat lijiye")
    assert s.warnings_never[0].blocked_nouns == []
    assert st.add_ingredient(s, "u_2", 2000, "carrots", "2", "kg") is not None
    st.add_warning(s, "u_3", 3000, "Never add water", ["water"], said="paani bilkul mat daalna")
    assert s.warnings_never[1].blocked_nouns == ["water"]


def test_unknown_triggers_are_dropped():
    s = RecipeState()
    st.add_active_step(s, "u_1", 1, "a", ["vague_qty", "made_up"])
    assert s.steps_ordered[0].triggers == ["vague_qty"]


def test_ids_are_never_reused_after_delete():
    s = RecipeState()
    a = st.add_active_step(s, "u_1", 1, "a")
    st.update_or_delete_node(s, "u_2", 2, a, delete=True)
    b = st.add_active_step(s, "u_3", 3, "b")
    assert a == "step_01" and b == "step_02"


def test_update_rejects_bad_field_and_unknown_node():
    s = RecipeState()
    a = st.add_active_step(s, "u_1", 1, "a")
    assert st.update_or_delete_node(s, "u_2", 2, a, "node_id", "x").startswith("error")
    assert st.update_or_delete_node(s, "u_2", 2, "step_99", "text", "x").startswith("error")
    d = st.add_deferred_step(s, "u_3", 3, "garnish", 1)
    assert st.update_or_delete_node(s, "u_4", 4, d, "insert_position", "later").startswith("error")
    assert st.update_or_delete_node(s, "u_4", 4, d, "insert_position", "2").startswith("updated")
    assert s.steps_deferred[0].insert_position == 2
    assert [e.op for e in s.audit_log].count("update") == 1


def test_strands_tools_mutate_same_state_and_use_real_timestamps():
    s = RecipeState()
    tools = {t.tool_name: t for t in st.make_tools(s, {"u_1": 1000, "u_2": 2000, "u_3": 3000, "u_4": 4000})}
    tools["add_warning"](utt_id="u_1", text="No water", blocked_nouns=["water"])
    assert tools["add_ingredient"](utt_id="u_2", name="paani", value="1", unit="cup").startswith("blocked")
    tools["add_tip"](utt_id="u_3", text="Garnish with kaju.")
    tools["add_tangent"](utt_id="u_4", text="Pinky's wedding story")
    assert len(s.suggestions_tips) == 1 and len(s.tangents_ignored) == 1
    assert s.suggestions_tips[0].timestamp_ms == 3000
