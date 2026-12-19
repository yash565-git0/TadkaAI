"""Deterministic recipe-state mutations (D-03, D-05) plus thin Strands @tool wrappers.

Every mutation appends an AuditEntry, so the full history of the recipe is
replayable. The LLM only decides *which* function to call; all rules (blocked
nouns, ids, diffs) live here and are unit-tested without Bedrock.
"""

from __future__ import annotations

import re
from typing import Any

from discourse.schemas import (
    AuditEntry,
    DeferredStep,
    Ingredient,
    RecipeState,
    Step,
    Tangent,
    TextNode,
    Warning,
)

# Words that mean the same blocked thing. A warning about any member blocks all of them.
SYNONYM_GROUPS: list[set[str]] = [
    {"water", "paani", "pani", "jal", "neer", "पानी"},
    {"milk", "doodh", "दूध"},
    {"sugar", "cheeni", "shakkar", "चीनी"},
    {"salt", "namak", "नमक"},
    {"oil", "tel", "तेल"},
]

_LIST_PREFIX = {
    "prep_before": "prep",
    "ingredients": "ing",
    "steps_ordered": "step",
    "steps_deferred": "dstep",
    "warnings_never": "warn",
    "suggestions_tips": "tip",
}


def _expand(nouns: list[str]) -> set[str]:
    out = {n.strip().lower() for n in nouns if n.strip()}
    for group in SYNONYM_GROUPS:
        if out & group:
            out |= group
    return out


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def _next_id(state: RecipeState, list_name: str) -> str:
    prefix = _LIST_PREFIX[list_name]
    nums = [
        int(n.node_id.rsplit("_", 1)[1])
        for n in getattr(state, list_name)
        if n.node_id.rsplit("_", 1)[-1].isdigit()
    ]
    # Deleted ids live on in the audit log; never reuse them.
    nums += [
        int(e.node_id.rsplit("_", 1)[1])
        for e in state.audit_log
        if e.node_id and e.node_id.startswith(prefix + "_") and e.node_id.rsplit("_", 1)[1].isdigit()
    ]
    return f"{prefix}_{max(nums, default=0) + 1:02d}"


def _audit(state: RecipeState, ts_ms: int, utt_id: str | None, op: str, **kw: Any) -> None:
    state.audit_log.append(AuditEntry(ts_ms=ts_ms, utt_id=utt_id, op=op, **kw))


def blocked_nouns(state: RecipeState) -> set[str]:
    return _expand([n for w in state.warnings_never for n in w.blocked_nouns])


def add_prep_step(state: RecipeState, utt_id: str, ts_ms: int, text: str) -> str:
    node = TextNode(node_id=_next_id(state, "prep_before"), utt_id=utt_id, timestamp_ms=ts_ms, text=text)
    state.prep_before.append(node)
    _audit(state, ts_ms, utt_id, "add", node_id=node.node_id, new=text, reason="BEFORE_PREP")
    return node.node_id


def add_active_step(
    state: RecipeState, utt_id: str, ts_ms: int, text: str, triggers: list[str] | None = None
) -> str:
    node = Step(
        node_id=_next_id(state, "steps_ordered"),
        utt_id=utt_id,
        timestamp_ms=ts_ms,
        text=text,
        triggers=triggers or [],
    )
    state.steps_ordered.append(node)
    _audit(state, ts_ms, utt_id, "add", node_id=node.node_id, new=text, reason="ACTIVE_STEP")
    return node.node_id


def add_deferred_step(
    state: RecipeState, utt_id: str, ts_ms: int, text: str, insert_position: int
) -> str:
    node = DeferredStep(
        node_id=_next_id(state, "steps_deferred"),
        utt_id=utt_id,
        timestamp_ms=ts_ms,
        text=text,
        insert_position=insert_position,
    )
    state.steps_deferred.append(node)
    _audit(state, ts_ms, utt_id, "add", node_id=node.node_id, new=text, reason="AFTER_FUTURE")
    return node.node_id


def add_ingredient(
    state: RecipeState,
    utt_id: str,
    ts_ms: int,
    name: str,
    value: str | None = None,
    unit: str | None = None,
    provenance: str = "spoken",
) -> str | None:
    """Add an ingredient unless a NEVER warning blocks it. Returns node_id or None if blocked."""
    hit = _words(name) & blocked_nouns(state)
    if hit:
        _audit(state, ts_ms, utt_id, "blocked", new=name, reason=f"NEVER_WARNING blocks {sorted(hit)}")
        return None
    node = Ingredient(
        node_id=_next_id(state, "ingredients"),
        name=name,
        value=value,
        unit=unit,
        provenance=provenance,
        utt_id=utt_id,
    )
    state.ingredients.append(node)
    _audit(state, ts_ms, utt_id, "add", node_id=node.node_id, new=node.model_dump(), reason="INGREDIENT")
    return node.node_id


def add_warning(
    state: RecipeState, utt_id: str, ts_ms: int, text: str, blocked: list[str] | None = None
) -> str:
    """Add a NEVER warning; also removes any already-added ingredient it now blocks."""
    node = Warning(
        node_id=_next_id(state, "warnings_never"),
        utt_id=utt_id,
        timestamp_ms=ts_ms,
        text=text,
        blocked_nouns=sorted({b.strip().lower() for b in blocked or [] if b.strip()}),
    )
    state.warnings_never.append(node)
    _audit(state, ts_ms, utt_id, "add", node_id=node.node_id, new=text, reason="NEVER_WARNING")

    banned = blocked_nouns(state)
    for ing in list(state.ingredients):
        if _words(ing.name) & banned:
            state.ingredients.remove(ing)
            _audit(
                state, ts_ms, utt_id, "delete", node_id=ing.node_id, old=ing.model_dump(),
                reason=f"retroactively blocked by {node.node_id}",
            )
    return node.node_id


def add_tip(state: RecipeState, utt_id: str, ts_ms: int, text: str) -> str:
    node = TextNode(node_id=_next_id(state, "suggestions_tips"), utt_id=utt_id, timestamp_ms=ts_ms, text=text)
    state.suggestions_tips.append(node)
    _audit(state, ts_ms, utt_id, "add", node_id=node.node_id, new=text, reason="SUGGESTION_TIP")
    return node.node_id


def add_tangent(state: RecipeState, utt_id: str, ts_ms: int, text: str, reason: str = "off_topic_story") -> None:
    state.tangents_ignored.append(Tangent(utt_id=utt_id, timestamp_ms=ts_ms, text=text, reason=reason))


def _find(state: RecipeState, node_id: str) -> tuple[list, Any] | None:
    for list_name in _LIST_PREFIX:
        items = getattr(state, list_name)
        for node in items:
            if node.node_id == node_id:
                return items, node
    return None


def update_or_delete_node(
    state: RecipeState,
    utt_id: str,
    ts_ms: int,
    node_id: str,
    field: str | None = None,
    new: Any = None,
    delete: bool = False,
    reason: str = "BACKTRACK_EDIT",
) -> str:
    """BACKTRACK_EDIT: mutate one field in place (or delete the node), logging old -> new."""
    found = _find(state, node_id)
    if found is None:
        return f"error: no node {node_id}"
    items, node = found

    if delete:
        items.remove(node)
        _audit(state, ts_ms, utt_id, "delete", node_id=node_id, old=node.model_dump(), reason=reason)
        return f"deleted {node_id}"

    if not field or field in {"node_id", "utt_id"} or field not in type(node).model_fields:
        return f"error: field {field!r} not editable on {node_id}"
    old = getattr(node, field)
    if isinstance(node, Ingredient) and field == "name" and _words(str(new)) & blocked_nouns(state):
        _audit(state, ts_ms, utt_id, "blocked", node_id=node_id, field=field, old=old, new=new,
               reason="NEVER_WARNING blocks rename")
        return f"error: {new!r} is blocked by a NEVER warning"
    setattr(node, field, new)
    _audit(state, ts_ms, utt_id, "update", node_id=node_id, field=field, old=old, new=new, reason=reason)
    return f"updated {node_id}.{field}: {old!r} -> {new!r}"


def summary(state: RecipeState) -> str:
    """Compact view of editable nodes for the routing agent's prompt."""
    lines = []
    for list_name in _LIST_PREFIX:
        for n in getattr(state, list_name):
            if isinstance(n, Ingredient):
                lines.append(f"{n.node_id}: {n.name} {n.value or '?'} {n.unit or ''}".rstrip())
            else:
                lines.append(f"{n.node_id}: {n.text}")
    return "\n".join(lines) or "(empty)"


def make_tools(state: RecipeState) -> list:
    """Strands @tool wrappers bound to one RecipeState. No logic here: each calls one function above."""
    from strands import tool

    @tool
    def tool_add_active_step(utt_id: str, ts_ms: int, text: str, triggers: list[str] | None = None) -> str:
        """ACTIVE_STEP: an action the cook is doing now. text is one clear English instruction."""
        return add_active_step(state, utt_id, ts_ms, text, triggers)

    @tool
    def tool_add_prep_step(utt_id: str, ts_ms: int, text: str) -> str:
        """BEFORE_PREP: something that should have been done before cooking (e.g. 'gajar pehle se ghis ke rakhna')."""
        return add_prep_step(state, utt_id, ts_ms, text)

    @tool
    def tool_add_ingredient(
        utt_id: str, ts_ms: int, name: str, value: str | None = None, unit: str | None = None
    ) -> str:
        """Record an ingredient with a SPOKEN quantity. Leave value/unit empty if the cook gave none (e.g. 'thoda sa')."""
        node_id = add_ingredient(state, utt_id, ts_ms, name, value, unit, "spoken" if value else "unknown")
        return node_id or f"blocked: {name} is forbidden by a NEVER warning"

    @tool
    def tool_add_warning(utt_id: str, ts_ms: int, text: str, blocked_nouns: list[str]) -> str:
        """NEVER_WARNING: something the cook says must never be done. blocked_nouns are ingredients that must not be added (e.g. ['water'])."""
        return add_warning(state, utt_id, ts_ms, text, blocked_nouns)

    @tool
    def tool_update_or_delete_node(
        utt_id: str, ts_ms: int, node_id: str, field: str | None = None, new: str | None = None, delete: bool = False
    ) -> str:
        """BACKTRACK_EDIT: the cook corrects herself (e.g. 'do nahi, ek chammach'). Edit one field of an existing node or delete it."""
        return update_or_delete_node(state, utt_id, ts_ms, node_id, field, new, delete)

    @tool
    def tool_add_deferred_step(utt_id: str, ts_ms: int, text: str, insert_position: int) -> str:
        """AFTER_FUTURE: a step the cook says to do later. insert_position is the steps_ordered index it belongs after."""
        return add_deferred_step(state, utt_id, ts_ms, text, insert_position)

    @tool
    def tool_add_tip(utt_id: str, ts_ms: int, text: str) -> str:
        """SUGGESTION_TIP: optional advice, not a required step (e.g. 'chaho toh kaju daal sakte ho')."""
        return add_tip(state, utt_id, ts_ms, text)

    @tool
    def tool_add_tangent(utt_id: str, ts_ms: int, text: str) -> str:
        """TANGENT: talk unrelated to the dish being cooked (family stories, chatter). Kept out of the recipe."""
        add_tangent(state, utt_id, ts_ms, text)
        return "ignored"

    return [
        tool_add_active_step,
        tool_add_prep_step,
        tool_add_ingredient,
        tool_add_warning,
        tool_update_or_delete_node,
        tool_add_deferred_step,
        tool_add_tip,
        tool_add_tangent,
    ]
