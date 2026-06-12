"""
OpenAI-compatible chat client wrapper used by ReasoningBank agents.

Many hosted LLM providers expose a /chat/completions API compatible with the
OpenAI Python SDK. This wrapper keeps the local agent interface stable
(`aask`/`ainvoke`/`ask`/`invoke`) while allowing the provider/model/base_url to
come from YAML config.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Iterable, List, Optional

from openai import AsyncOpenAI, OpenAI

logger = logging.getLogger(__name__)


class OpenAICompatibleLLMClient:
    """Thin adapter from ReasoningBank's LLM interface to OpenAI chat APIs."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: Optional[str] = None,
        provider: str = "openai-compatible",
        max_token: int = 8192,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        timeout: float = 60,
        max_retries: int = 2,
        max_tokens_param: str = "max_tokens",
        request_params: Optional[Dict[str, Any]] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ):
        if not api_key:
            raise ValueError("api_key is required for OpenAI-compatible LLMs")
        if not model:
            raise ValueError("model is required for OpenAI-compatible LLMs")

        client_kwargs: Dict[str, Any] = {
            "api_key": api_key,
            "timeout": timeout,
            "max_retries": max_retries,
        }
        if base_url:
            client_kwargs["base_url"] = base_url

        self.client = OpenAI(**client_kwargs)
        self.async_client = AsyncOpenAI(**client_kwargs)
        self.provider = provider
        self.model = model
        self.base_url = base_url
        self.max_token = max_token
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens_param = max_tokens_param
        self.request_params = request_params or {}
        self.extra_body = extra_body or {}

    def _build_messages(
        self,
        prompt: str,
        system_msgs: Optional[Iterable[str]] = None,
        system_prompt: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if system_msgs:
            messages.extend({"role": "system", "content": msg} for msg in system_msgs if msg)
        messages.append({"role": "user", "content": prompt})
        return messages

    def _build_request(
        self,
        messages: List[Dict[str, str]],
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        request: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }

        token_limit = max_tokens if max_tokens is not None else self.max_token
        if token_limit:
            request[self.max_tokens_param] = token_limit
        if self.temperature is not None:
            request["temperature"] = self.temperature
        if self.top_p is not None:
            request["top_p"] = self.top_p
        if self.request_params:
            request.update(self.request_params)
        if self.extra_body:
            request["extra_body"] = self.extra_body

        return request

    @staticmethod
    def _message_to_text(message: Any) -> str:
        content = getattr(message, "content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: List[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    text = item.get("text") or item.get("content")
                    if isinstance(text, str):
                        parts.append(text)
                else:
                    text = getattr(item, "text", None)
                    if isinstance(text, str):
                        parts.append(text)
            return "".join(parts)
        return "" if content is None else str(content)

    @classmethod
    def _response_to_text(cls, response: Any) -> str:
        usage = getattr(response, "usage", None)
        if usage is not None:
            logger.info("[LLM-USAGE] %s", usage)
        if not response.choices:
            return ""
        return cls._message_to_text(response.choices[0].message)

    async def aask(
        self,
        prompt: str,
        system_msgs: Optional[Iterable[str]] = None,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        messages = self._build_messages(prompt, system_msgs=system_msgs, system_prompt=system_prompt)
        response = await self.async_client.chat.completions.create(
            **self._build_request(messages, max_tokens=max_tokens)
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
        messages = self._build_messages(prompt, system_msgs=system_msgs)
        response = self.client.chat.completions.create(
            **self._build_request(messages, max_tokens=max_tokens)
        )
        return self._response_to_text(response)

    def invoke(self, prompt: str, max_tokens: Optional[int] = None) -> str:
        return self.ask(prompt, max_tokens=max_tokens)

    def __repr__(self) -> str:
        base_url = self.base_url or "https://api.openai.com/v1"
        return f"OpenAICompatibleLLMClient(provider={self.provider}, model={self.model}, base_url={base_url})"
