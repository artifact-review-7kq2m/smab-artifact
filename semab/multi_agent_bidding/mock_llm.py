"""Small mock LLM used for smoke tests that should not call paid APIs."""

from __future__ import annotations

import hashlib
import json
from typing import Iterable, Optional


class MockLLM:
    """Deterministic JSON-producing LLM replacement for local tests."""

    def _response(self, prompt: str) -> str:
        digest = hashlib.sha256(prompt.encode("utf-8")).digest()
        raw = int.from_bytes(digest[:2], "big") / 65535.0
        adjustment = round((raw - 0.5) * 0.2, 4)
        payload = {
            "insight": "Mock insight for local smoke testing; this is not a real model decision.",
            "analysis": "Mock analysis keeps the parser path alive without using a paid API.",
            "range_analysis": {
                "[-0.1, 0.1]": "Small deterministic adjustment for smoke testing."
            },
            "adjustment": adjustment,
            "reason": "Deterministic mock response generated from the prompt hash.",
        }
        return json.dumps(payload, ensure_ascii=False)

    def ask(
        self,
        prompt: str,
        system_msgs: Optional[Iterable[str]] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        return self._response(prompt)

    def invoke(self, prompt: str, max_tokens: Optional[int] = None) -> str:
        return self.ask(prompt, max_tokens=max_tokens)

    async def aask(
        self,
        prompt: str,
        system_msgs: Optional[Iterable[str]] = None,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        return self._response(prompt)

    async def ainvoke(self, prompt: str, max_tokens: Optional[int] = None) -> str:
        return await self.aask(prompt, max_tokens=max_tokens)
