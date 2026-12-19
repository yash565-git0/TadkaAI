"""Frozen contract models for utterances.json and recipe_state.json (Person 2 owns, Person 3 imports)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Trigger = Literal["vague_qty", "deictic", "visual_cue"]
Provenance = Literal["spoken", "visual_estimate", "unknown"]


class Utterance(BaseModel):
    utt_id: str
    start_ms: int
    end_ms: int
    speaker: str
    background_voice: bool = False
    raw_text: str
    clean_text: str = ""
    resolved_text: str = ""
    english_gloss: str = ""
    fillers_removed: list[str] = Field(default_factory=list)
    triggers: list[Trigger] = Field(default_factory=list)


class TextNode(BaseModel):
    """Shape shared by prep_before, suggestions_tips and steps_ordered items."""

    model_config = ConfigDict(validate_assignment=True)  # LLM edits are type-checked

    node_id: str
    utt_id: str
    timestamp_ms: int
    text: str


class Step(TextNode):
    triggers: list[Trigger] = Field(default_factory=list)


class DeferredStep(Step):
    insert_position: int  # index into steps_ordered where this step belongs


class Warning(TextNode):
    blocked_nouns: list[str] = Field(default_factory=list)


class Ingredient(BaseModel):
    model_config = ConfigDict(validate_assignment=True)

    node_id: str
    name: str
    value: str | None = None
    unit: str | None = None
    provenance: Provenance = "unknown"
    utt_id: str


class Tangent(BaseModel):
    utt_id: str
    timestamp_ms: int
    text: str
    reason: str = "off_topic_story"


class Checkpoint(BaseModel):
    """Pause > 6 s in the cook's speech; a likely 'wait for it' moment."""

    ms: int
    gap_ms: int


class AuditEntry(BaseModel):
    ts_ms: int
    utt_id: str | None = None
    op: Literal["add", "update", "delete", "blocked", "llm_fallback"]
    node_id: str | None = None
    field: str | None = None
    old: Any = None
    new: Any = None
    reason: str = ""


class RecipeState(BaseModel):
    recipe_title: str = ""
    active_topic: str = ""
    prep_before: list[TextNode] = Field(default_factory=list)
    ingredients: list[Ingredient] = Field(default_factory=list)
    steps_ordered: list[Step] = Field(default_factory=list)
    steps_deferred: list[DeferredStep] = Field(default_factory=list)
    warnings_never: list[Warning] = Field(default_factory=list)
    suggestions_tips: list[TextNode] = Field(default_factory=list)
    tangents_ignored: list[Tangent] = Field(default_factory=list)
    pending_actions: list[dict[str, Any]] = Field(default_factory=list)  # filled by Person 3 (V-05)
    conflicts: list[dict[str, Any]] = Field(default_factory=list)  # filled by Person 3 (V-02)
    checkpoints: list[Checkpoint] = Field(default_factory=list)
    audit_log: list[AuditEntry] = Field(default_factory=list)
