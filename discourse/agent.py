"""Layer 2/3 agents (D-02, D-03, D-05) on Strands + Bedrock.

Per batch of utterances:
  1. Discourse turn (no tools, structured output): clean / resolve / gloss / triggers.
  2. Routing turn (tools only): the agent files each utterance into the recipe state via
     the deterministic functions in discourse/state.py.
Never mixes tools and JSON output in one turn. A batch that keeps failing degrades to
deterministic output and is recorded in audit_log; the pipeline itself never dies on an LLM error.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Callable

from pydantic import BaseModel, Field

from discourse import asr
from discourse import state as st
from discourse.schemas import AuditEntry, RecipeState, Utterance
from services.logging_utils import get_logger, log_stage

logger = get_logger("andaaz_se.agent")

BATCH = int(os.environ.get("LLM_BATCH", "16"))  # utterances per LLM turn
CONTEXT = 2

TRIGGER_PATTERNS = {
    "vague_qty": r"\b(thoda|thodi|thode|chutki|chutkibhar|zara|andaaz|andaz|little|bit|pinch|some|thoda\s*sa)\b",
    "deictic": r"\b(isme|ismein|isko|usme|usko|wahi|vahi|ye|yeh|yahi|this|that|these|those|here)\b",
    "visual_cue": r"\b(jab\s+tak|tab\s+tak|golden|brown|rang|colou?r|chhode|chhodne|until|till|gaadha|thick|soft|naram)\b",
}
_TRIGGER_RE = {k: re.compile(v, re.IGNORECASE) for k, v in TRIGGER_PATTERNS.items()}


def regex_triggers(text: str) -> list[str]:
    return [k for k, rx in _TRIGGER_RE.items() if rx.search(text)]


# ---------------------------------------------------------------- models


def llm_models() -> tuple[Any, Any | None]:
    """(primary, fallback) Strands models. LLM_PROVIDER=bedrock (default) or gemini."""
    if os.environ.get("LLM_PROVIDER", "bedrock") == "gemini":
        return gemini_models()
    return bedrock_models()


def gemini_models() -> tuple[Any, Any | None]:
    """Gemini API (free tier) stand-in until Bedrock access exists. Fallback uses a
    separate model so a per-model free-tier rate limit does not stop the pipeline."""
    from strands.models.gemini import GeminiModel

    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set.")

    from google import genai

    # One shared client: Strands otherwise builds a client per request, and each one's
    # async close fires after its event loop is gone ("Event loop is closed" noise).
    client = genai.Client(api_key=key)

    def make(model_id: str) -> Any:
        return GeminiModel(client=client, model_id=model_id, params={"temperature": 0.0})

    fb_id = os.environ.get("GEMINI_FALLBACK_MODEL_ID", "gemini-2.5-flash-lite")
    return make(os.environ.get("GEMINI_MODEL_ID", "gemini-2.5-flash")), make(fb_id) if fb_id else None


def bedrock_models() -> tuple[Any, Any | None]:
    """(primary, fallback) BedrockModel from env. IDs must be verified per account (Phase 7)."""
    from strands.models import BedrockModel

    model_id = os.environ.get("BEDROCK_MODEL_ID")
    if not model_id:
        raise RuntimeError("BEDROCK_MODEL_ID is not set (Nova 2 Lite model or inference profile id).")
    region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
    primary = BedrockModel(model_id=model_id, region_name=region, temperature=0.0)
    fb_id = os.environ.get("BEDROCK_FALLBACK_MODEL_ID")
    fallback = BedrockModel(model_id=fb_id, region_name=region, temperature=0.0) if fb_id else None
    return primary, fallback


def _attempts(primary: Any, fallback: Any | None) -> list[Any]:
    """Primary twice (transient errors), then the fallback model (quota / hard failures)."""
    return [primary, primary] + ([fallback] if fallback is not None else [])


# ---------------------------------------------------------------- D-02 discourse


class UttOut(BaseModel):
    utt_id: str
    clean_text: str = Field(description="Romanized Hinglish (Latin script), fillers removed, meaning unchanged.")
    resolved_text: str = Field(description="English instruction with pronouns like isme/wahi replaced by the actual pan contents.")
    english_gloss: str = Field(description="Faithful literal English translation.")
    fillers_removed: list[str] = Field(default_factory=list)
    triggers: list[str] = Field(default_factory=list, description="Subset of: vague_qty, deictic, visual_cue")


class DiscourseBatch(BaseModel):
    """Cleaned versions of the target utterances, one per utt_id, same order."""

    dish: str = Field(default="", description="Name of the dish being cooked, if clear so far, else empty.")
    utterances: list[UttOut]


DISCOURSE_PROMPT = """You clean transcripts of an Indian home cook (often a grandmother) speaking Hindi,
Hinglish and English while cooking. The ASR output may mix Devanagari and Latin script and contain
mis-heard words. For every TARGET utterance return:
- clean_text: romanized Hinglish in Latin script, fillers (arre, toh, haan, matlab, na, dekho) removed.
- resolved_text: one English sentence where words like isme/ismein/isko/wahi/ye are replaced by what is
  actually in the pan (use PAN STATE and CONTEXT). Keep quantities exactly as spoken; never invent numbers.
- english_gloss: literal English translation.
- fillers_removed, triggers (vague_qty for vague amounts like thoda sa/chutki; deictic for pointing words;
  visual_cue for 'cook until it looks/feels X').
Return every TARGET utt_id exactly once. CONTEXT utterances are for reference only."""


def _pan_state(state: RecipeState) -> str:
    ings = ", ".join(i.name for i in state.ingredients) or "nothing yet"
    last = state.steps_ordered[-1].text if state.steps_ordered else "none"
    return f"In the pan so far: {ings}. Last step: {last}"


def _fallback_utt(u: dict[str, Any]) -> Utterance:
    return Utterance(**u, clean_text=u["raw_text"], triggers=regex_triggers(u["raw_text"]))


def discourse_batch(
    targets: list[dict[str, Any]],
    context: list[Utterance],
    state: RecipeState,
    models: list[Any],
    new_agent: Callable[..., Any],
) -> tuple[list[Utterance], str]:
    """Clean one batch. Returns (utterances, dish). Falls back per utterance if the model skips one."""
    prompt = json.dumps(
        {
            "PAN STATE": _pan_state(state),
            "DISH SO FAR": state.recipe_title or "unknown",
            "CONTEXT": [{"utt_id": c.utt_id, "text": c.clean_text or c.raw_text} for c in context],
            "TARGET": [{"utt_id": u["utt_id"], "text": u["raw_text"]} for u in targets],
        },
        ensure_ascii=False,
    )
    want = {u["utt_id"] for u in targets}
    last_err: Exception | None = None
    for model in models:
        try:
            out: DiscourseBatch = new_agent(model, DISCOURSE_PROMPT)(
                prompt, structured_output_model=DiscourseBatch
            ).structured_output
            got = {o.utt_id: o for o in out.utterances if o.utt_id in want}
            if not got:
                raise ValueError("model returned none of the target utt_ids")
            result = []
            for u in targets:
                o = got.get(u["utt_id"])
                if o is None:
                    result.append(_fallback_utt(u))
                    continue
                trig = sorted(
                    ({t for t in o.triggers if t in TRIGGER_PATTERNS} | set(regex_triggers(u["raw_text"] + " " + o.clean_text)))
                )
                result.append(
                    Utterance(
                        **u,
                        clean_text=o.clean_text,
                        resolved_text=o.resolved_text,
                        english_gloss=o.english_gloss,
                        fillers_removed=o.fillers_removed,
                        triggers=trig,
                    )
                )
            return result, out.dish.strip()
        except Exception as exc:  # noqa: BLE001 - any model/validation error -> next attempt
            last_err = exc
    state.audit_log.append(
        AuditEntry(ts_ms=targets[0]["start_ms"], op="llm_fallback", reason=f"discourse: {last_err}"[:300])
    )
    return [_fallback_utt(u) for u in targets], ""


# ---------------------------------------------------------------- D-03 / D-05 routing


ROUTER_PROMPT = """You build a recipe from a home cook's speech, one batch at a time, ONLY by calling tools.
Dish: {dish}. For each utterance decide what it is and call the matching tool(s):
- doing an action now -> add_active_step (and add_ingredient for each ingredient it adds)
- add_ingredient only for an ingredient NOT already in the nodes below. A detail about a listed one
  ('full fat doodh') -> update_or_delete_node on it. Add it again only for a second, separate portion
  (more ghee at the end)
- something that should have been done BEFORE cooking (even if said late, e.g. 'pehle se ... rakh lena') -> add_prep_step
- 'never / mat karna' -> add_warning. blocked_nouns ONLY for an ingredient that must never go in at all
  ('paani mat daalna' -> ['water']). A warning about timing, amount or manner of something that IS used
  ('cheeni late mat daalna', 'patli kadhai mat lena') gets blocked_nouns=[]
- a self-correction ('nahi nahi', 'do nahi ek', 'galat bola') -> update_or_delete_node on the EXISTING node_id below; do NOT add a new node.
  Offering an alternative ('agar X nahi dalna chahte toh Y') is NOT a correction: never delete or edit X for it
- a step announced for later while doing something else now ('baad mein kaju daalenge') -> add_deferred_step.
  If the cook is doing it now, even at the end ('last mein main add kar raha hoon'), it is add_active_step
- optional advice ('chaho toh', 'agar pasand ho') or an alternative / substitute ('khoya nahi hai toh
  gaadha doodh daal sakte ho') -> add_tip. Never add a substitute as a step or ingredient
- reassurance, praise, reasons and commentary ('tension mat lo', 'isse richness aati hai', 'bahut simple
  recipe hai', 'taste ultimate aata hai') -> no tool. add_tip only for advice a reader would act on
- talk not about this dish -> add_tangent
- pure filler or acknowledgements -> no tool.
Quantities: only pass value/unit when a number was actually said; 'thoda sa' means leave them empty.
value is digits ('do' -> '2', 'aadha' -> '1/2', 'ek ya do' -> '1-2'). Write every step, tip and warning text in English.
Current recipe nodes:
{summary}"""


def _snapshot(state: RecipeState) -> RecipeState:
    return state.model_copy(deep=True)


def _restore(state: RecipeState, snap: RecipeState) -> None:
    for f in RecipeState.model_fields:
        setattr(state, f, getattr(snap, f))


def _deterministic_route(state: RecipeState, utts: list[Utterance]) -> None:
    """Last resort when every model attempt failed: keep cooking talk as plain steps."""
    for u in utts:
        text = u.resolved_text or u.clean_text or u.raw_text
        words = set(re.findall(r"\w+", text.lower()))
        if words & asr.CULINARY:
            st.add_active_step(state, u.utt_id, u.start_ms, text, list(u.triggers))


def route_batch(
    utts: list[Utterance],
    state: RecipeState,
    models: list[Any],
    new_agent: Callable[..., Any],
) -> None:
    fg = [u for u in utts if not u.background_voice]
    if not fg:
        return
    times = {u.utt_id: u.start_ms for u in fg}
    prompt = json.dumps(
        [
            {"utt_id": u.utt_id, "said": u.clean_text or u.raw_text, "meaning": u.resolved_text, "triggers": u.triggers}
            for u in fg
        ],
        ensure_ascii=False,
    )
    said = {u.utt_id: f"{u.raw_text} {u.clean_text}" for u in fg}
    snap = _snapshot(state)
    last_err: Exception | None = None
    for model in models:
        try:
            system = ROUTER_PROMPT.format(dish=state.recipe_title or "unknown", summary=st.summary(state))
            new_agent(model, system, tools=st.make_tools(state, times, said))(prompt)
            return
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            _restore(state, snap)  # undo half-applied tool calls before retrying
    state.audit_log.append(AuditEntry(ts_ms=fg[0].start_ms, op="llm_fallback", reason=f"routing: {last_err}"[:300]))
    _deterministic_route(state, fg)


# ---------------------------------------------------------------- driver


def default_agent_factory(model: Any, system_prompt: str, tools: list | None = None) -> Any:
    from strands import Agent

    return Agent(model=model, system_prompt=system_prompt, tools=tools or [], callback_handler=None)


def process(
    raw_utts: list[dict[str, Any]],
    state: RecipeState,
    primary: Any,
    fallback: Any | None = None,
    new_agent: Callable[..., Any] = default_agent_factory,
    video_id: str = "",
) -> list[Utterance]:
    """Run discourse + routing over all utterances in batches; mutates state, returns utterances."""
    models = _attempts(primary, fallback)
    done: list[Utterance] = []
    for i in range(0, len(raw_utts), BATCH):
        batch = raw_utts[i : i + BATCH]
        fg = [u for u in batch if not u["background_voice"]]
        bg = [_fallback_utt(u) for u in batch if u["background_voice"]]  # no LLM spend on background chatter
        cleaned, dish = discourse_batch(fg, done[-CONTEXT:], state, models, new_agent) if fg else ([], "")
        if dish and not state.recipe_title:
            state.recipe_title = dish
            state.active_topic = re.sub(r"\W+", "_", dish.lower()).strip("_")
        route_batch(cleaned, state, models, new_agent)
        done += sorted(cleaned + bg, key=lambda u: u.start_ms)
        log_stage(logger, video_id, "DISCOURSE_BATCH", batch=i // BATCH, utterances=len(batch))
    return done
