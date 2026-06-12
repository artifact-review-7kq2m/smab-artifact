"""Anthropic Claude client wrapper for ReasoningBank agents."""

from __future__ import annotations

import logging
from typing import Any, Dict, Iterable, List, Optional

from anthropic import Anthropic, AsyncAnthropic

logger = logging.getLogger(__name__)


class AnthropicLLMClient:
    """Adapter from ReasoningBank's LLM interface to Anthropic Messages API."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: Optional[str] = None,
        max_token: int = 4096,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        timeout: float = 180,
        max_retries: int = 3,
        request_params: Optional[Dict[str, Any]] = None,
    ):
        if not api_key:
            raise ValueError("api_key is required for Anthropic LLMs")
        if not model:
            raise ValueError("model is required for Anthropic LLMs")

        client_kwargs: Dict[str, Any] = {
            "api_key": api_key,
            "timeout": timeout,
            "max_retries": max_retries,
        }
        if base_url:
            client_kwargs["base_url"] = base_url

        self.client = Anthropic(**client_kwargs)
        self.async_client = AsyncAnthropic(**client_kwargs)
        self.model = model
        self.base_url = base_url
        self.max_token = max_token
        self.temperature = temperature
        self.top_p = top_p
        self.request_params = request_params or {}

    def _build_request(
        self,
        prompt: str,
        system_msgs: Optional[Iterable[str]] = None,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        system_parts: List[str] = []
        if system_prompt:
            system_parts.append(system_prompt)
        if system_msgs:
            system_parts.extend(msg for msg in system_msgs if msg)

        request: Dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens if max_tokens is not None else self.max_token,
        }
        if system_parts:
            request["system"] = "\n\n".join(system_parts)
        if self.temperature is not None:
            request["temperature"] = self.temperature
        if self.top_p is not None:
            request["top_p"] = self.top_p
        if self.request_params:
            request.update(self.request_params)
        return request

    @staticmethod
    def _response_to_text(response: Any) -> str:
        usage = getattr(response, "usage", None)
        if usage is not None:
            logger.info("[LLM-USAGE] %s", usage)

        parts: List[str] = []
        for block in getattr(response, "content", []) or []:
            text = getattr(block, "text", None)
            if isinstance(text, str):
                parts.append(text)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "".join(parts)

    async def aask(
        self,
        prompt: str,
        system_msgs: Optional[Iterable[str]] = None,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        response = await self.async_client.messages.create(
            **self._build_request(
                prompt,
                system_msgs=system_msgs,
                system_prompt=system_prompt,
                max_tokens=max_tokens,
            )
        )
        return self._response_to_text(response)

    async def ainvoke(self, prompt: str, max_tokens: Optional[int] = None) -> str:
        return await self.aask(prompt, max_tokens=max_tokens)

    def ask(
        self,
        prompt: str,
        system_msgs: Optional[Iterable[str]] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        response = self.client.messages.create(
            **self._build_request(prompt, system_msgs=system_msgs, max_tokens=max_tokens)
        )
        return self._response_to_text(response)

    def invoke(self, prompt: str, max_tokens: Optional[int] = None) -> str:
        return self.ask(prompt, max_tokens=max_tokens)

    def __repr__(self) -> str:
        base_url = self.base_url or "https://api.anthropic.com"
        return f"AnthropicLLMClient(model={self.model}, base_url={base_url})"
