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
    st.add_ingredient(s, "u_1", 1000, "Pani", "1", "cup")
    st.add_warning(s, "u_2", 2000, "Paani mat daalna.", ["water"])
    assert s.ingredients == []
    assert s.audit_log[-1].op == "delete"
    assert st.add_ingredient(s, "u_3", 3000, "jal") is None
    assert st.add_ingredient(s, "u_4", 4000, "Watermelon") is not None  # word match, not substring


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


def test_strands_tools_mutate_same_state():
    s = RecipeState()
    tools = {t.tool_name: t for t in st.make_tools(s)}
    tools["tool_add_warning"](utt_id="u_1", ts_ms=1, text="No water", blocked_nouns=["water"])
    out = tools["tool_add_ingredient"](utt_id="u_2", ts_ms=2, name="paani", value="1", unit="cup")
    assert out.startswith("blocked")
    tools["tool_add_tip"](utt_id="u_3", ts_ms=3, text="Garnish with kaju.")
    tools["tool_add_tangent"](utt_id="u_4", ts_ms=4, text="Pinky's wedding story")
    assert len(s.suggestions_tips) == 1 and len(s.tangents_ignored) == 1
