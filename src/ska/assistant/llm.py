"""Optional LLM client. The agent works without it (rule-based mode); with it, routing, grading,
query rewriting and answer writing are done by Claude. The LLM never receives the caller's team and has
no tools: it only sees text that retrieval already filtered by access control."""

from __future__ import annotations

import json
import re
from typing import Protocol


class LLM(Protocol):
    def complete_json(self, system: str, user: str, max_tokens: int = 700) -> dict: ...


class AnthropicLLM:
    def __init__(self, api_key: str, model: str):
        import anthropic

        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model

    def complete_json(self, system: str, user: str, max_tokens: int = 700) -> dict:
        msg = self._client.messages.create(
            model=self._model,
            max_tokens=max_tokens,
            temperature=0,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        return parse_json_object(text)


def parse_json_object(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("LLM did not return a JSON object")
    data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("LLM JSON is not an object")
    return data
