"""A Strands Model that replays scripted turns, so the REAL Strands agent loop, tool
schemas, tool execution and structured-output path run in tests. Only the LLM's
replies are canned (Bedrock is not reachable offline)."""

from __future__ import annotations

import json
from typing import Any

from strands.models.model import Model


class ScriptedModel(Model):
    def __init__(self, turns: list[Any]):
        # each turn: list of (tool_name | None, args_or_text), or an Exception to raise
        self.turns = list(turns)
        self.prompts: list[Any] = []

    def update_config(self, **kw: Any) -> None:
        pass

    def get_config(self) -> dict:
        return {}

    async def structured_output(self, output_model, prompt, system_prompt=None, **kw):  # pragma: no cover
        raise NotImplementedError

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kw):
        self.prompts.append((system_prompt, messages[-1]))
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        yield {"messageStart": {"role": "assistant"}}
        for i, (name, payload) in enumerate(turn):
            if name is None:
                yield {"contentBlockStart": {"start": {}}}
                yield {"contentBlockDelta": {"delta": {"text": payload}}}
            else:
                yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": f"t{len(self.prompts)}_{i}", "name": name}}}}
                yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(payload)}}}}
            yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "tool_use" if any(n for n, _ in turn) else "end_turn"}}
