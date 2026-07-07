"""LLM providers for synthesis."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from typing import Any

import anthropic
from anthropic import Anthropic

from sciquery.config import get_settings
from sciquery.synthesis.base import BaseLLMProvider


class AnthropicProvider(BaseLLMProvider):
    def __init__(self, model: str, api_key: str | None = None) -> None:
        self.model = model
        self.api_key = api_key
        self._client: Anthropic | None = None

    @property
    def client(self) -> Anthropic:
        if self._client is None:
            self._client = Anthropic(api_key=self.api_key)
        return self._client

    def complete(self, system: str, prompt: str, max_tokens: int, temperature: float) -> str:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
        }
        try:
            response = self.client.messages.create(**kwargs)
        except anthropic.BadRequestError as exc:
            if "temperature" not in str(exc).lower():
                raise
            # Newer Claude models reject non-default temperature; retry with it omitted.
            kwargs.pop("temperature")
            response = self.client.messages.create(**kwargs)
        return "".join(block.text for block in response.content if block.type == "text")


class MockLLMProvider(BaseLLMProvider):
    def __init__(self, responses: Iterable[str] | None = None) -> None:
        self.responses = deque(responses or [])
        self.calls: list[dict[str, object]] = []

    def complete(self, system: str, prompt: str, max_tokens: int, temperature: float) -> str:
        self.calls.append(
            {
                "system": system,
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        if not self.responses:
            msg = "MockLLMProvider has no scripted responses left"
            raise RuntimeError(msg)
        return self.responses.popleft()


def get_provider(
    settings: object | None = None,
    *,
    llm_provider: str | None = None,
    anthropic_model: str | None = None,
    anthropic_api_key: str | None = None,
    mock_responses: Iterable[str] | None = None,
) -> BaseLLMProvider:
    settings = settings or get_settings()
    settings_any: Any = settings
    provider_name = llm_provider or str(getattr(settings_any, "llm_provider", "anthropic"))
    if provider_name == "mock":
        return MockLLMProvider(mock_responses)
    if provider_name == "anthropic":
        model = anthropic_model or str(settings_any.anthropic_model)
        api_key = (
            anthropic_api_key
            if anthropic_api_key is not None
            else getattr(settings_any, "anthropic_api_key", None)
        )
        return AnthropicProvider(model=model, api_key=api_key)
    msg = f"Unsupported LLM provider: {provider_name}"
    raise ValueError(msg)
