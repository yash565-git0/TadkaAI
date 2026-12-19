"""Deterministic recipe-state mutations (D-03, D-05) plus thin Strands @tool wrappers.

Every mutation appends an AuditEntry, so the full history of the recipe is
replayable. The LLM only decides *which* function to call; all rules (blocked
nouns, ids, diffs) live here and are unit-tested without Bedrock.
"""

from __future__ import annotations

import re
from typing import Any, get_args

from pydantic import ValidationError

from discourse.schemas import (
    AuditEntry,
    DeferredStep,
    Ingredient,
    RecipeState,
    Step,
    Tangent,
    TextNode,
    Trigger,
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
        triggers=[t for t in triggers or [] if t in get_args(Trigger)],  # drop model-invented labels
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


# A NEVER warning bans an ingredient only when the cook's own words are about adding it.
# 'moti gajar mat lijiye' (don't take thick carrots) must not ban carrots.
_ADD_VERB = re.compile(r"\b(daal\w*|dal(o|na|ne|en|iye|enge|ein|te)?|add\w*|mila\w*|put\w*|pour\w*|use|istemal)\b", re.I)


def add_warning(
    state: RecipeState, utt_id: str, ts_ms: int, text: str, blocked: list[str] | None = None,
    said: str | None = None,
) -> str:
    """Add a NEVER warning; also removes any already-added ingredient it now blocks.

    An ingredient the cook gave a spoken quantity for was really added, so a warning
    naming it is about timing or manner ('cheeni late mat daalna'), not a ban: that
    noun is dropped from blocked_nouns instead of deleting the ingredient.
    """
    nouns = {b.strip().lower() for b in blocked or [] if b.strip()}
    if said is not None and not _ADD_VERB.search(said):
        if nouns:
            _audit(state, ts_ms, utt_id, "blocked", old=sorted(nouns), reason="not banned: no adding verb in the speech")
        nouns = set()
    spoken = set().union(*(_words(i.name) for i in state.ingredients if i.provenance == "spoken" and i.value))
    kept = {n for n in nouns if not _expand([n]) & spoken}
    node = Warning(
        node_id=_next_id(state, "warnings_never"),
        utt_id=utt_id,
        timestamp_ms=ts_ms,
        text=text,
        blocked_nouns=sorted(kept),
    )
    if nouns - kept:
        _audit(state, ts_ms, utt_id, "blocked", node_id=node.node_id, old=sorted(nouns - kept),
               reason="not banned: already added with a spoken quantity")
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
    try:
        setattr(node, field, new)
    except ValidationError as exc:
        return f"error: invalid {field}={new!r}: {exc.errors()[0]['msg']}"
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


def make_tools(state: RecipeState, utt_times: dict[str, int], utt_said: dict[str, str] | None = None) -> list:
    """Strands @tool wrappers bound to one RecipeState. No logic here: each calls one function above.

    Tools take utt_id only; the timestamp comes from the real utterance, so the model can
    never invent one. An unknown utt_id is reported back to the model as an error.
    """
    from strands import tool

    from discourse import state as _s  # tool names below shadow the module functions

    def ts(utt_id: str) -> int:
        if utt_id not in utt_times:
            raise ValueError(f"unknown utt_id {utt_id!r}; use one from the list given")
        return utt_times[utt_id]

    @tool
    def add_active_step(utt_id: str, text: str, triggers: list[str] | None = None) -> str:
        """ACTIVE_STEP: an action the cook is doing now. text is one clear English instruction."""
        return _s.add_active_step(state, utt_id, ts(utt_id), text, triggers)

    @tool
    def add_prep_step(utt_id: str, text: str) -> str:
        """BEFORE_PREP: something that should be done before cooking starts (e.g. 'gajar pehle se ghis ke rakhna'), even if said late."""
        return _s.add_prep_step(state, utt_id, ts(utt_id), text)

    @tool
    def add_ingredient(utt_id: str, name: str, value: str | None = None, unit: str | None = None) -> str:
        """Record an ingredient. Give value/unit ONLY if the cook said a number ('do chammach' -> 2 tbsp); for vague amounts ('thoda sa') leave them empty."""
        node_id = _s.add_ingredient(
            state, utt_id, ts(utt_id), name, value, unit, "spoken" if value else "unknown"
        )
        return node_id or f"blocked: {name} is forbidden by a NEVER warning"

    @tool
    def add_warning(utt_id: str, text: str, blocked_nouns: list[str]) -> str:
        """NEVER_WARNING: something that must never be done (e.g. 'paani mat daalna'). blocked_nouns: ingredients that must not be added, in English (e.g. ['water'])."""
        return _s.add_warning(state, utt_id, ts(utt_id), text, blocked_nouns, (utt_said or {}).get(utt_id))

    @tool
    def update_or_delete_node(
        utt_id: str, node_id: str, field: str | None = None, new: str | None = None, delete: bool = False
    ) -> str:
        """BACKTRACK_EDIT: the cook corrects herself (e.g. 'do nahi, ek chammach'). Edit one field (text, name, value, unit) of an EXISTING node_id, or delete it."""
        return _s.update_or_delete_node(state, utt_id, ts(utt_id), node_id, field, new, delete)

    @tool
    def add_deferred_step(utt_id: str, text: str, insert_position: int) -> str:
        """AFTER_FUTURE: a step to do later (e.g. 'baad mein kaju daalenge'). insert_position: index in steps_ordered it belongs at."""
        return _s.add_deferred_step(state, utt_id, ts(utt_id), text, insert_position)

    @tool
    def add_tip(utt_id: str, text: str) -> str:
        """SUGGESTION_TIP: optional advice, not a required step (e.g. 'chaho toh kaju daal sakte ho')."""
        return _s.add_tip(state, utt_id, ts(utt_id), text)

    @tool
    def add_tangent(utt_id: str, text: str) -> str:
        """TANGENT: talk unrelated to the dish (family stories, chatter). Kept out of the recipe."""
        _s.add_tangent(state, utt_id, ts(utt_id), text)
        return "ignored"

    return [
        add_active_step,
        add_prep_step,
        add_ingredient,
        add_warning,
        update_or_delete_node,
        add_deferred_step,
        add_tip,
        add_tangent,
    ]
