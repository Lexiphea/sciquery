from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from typing import Any, Protocol

import anthropic
import httpx
from anthropic import Anthropic, AsyncAnthropic

from sciquery.config import get_settings
from sciquery.synthesis.base import BaseLLMProvider


class _AnthropicMessages(Protocol):
    def create(self, **kwargs: Any) -> Any: ...


class _AnthropicClient(Protocol):
    @property
    def messages(self) -> _AnthropicMessages: ...

    def close(self) -> None: ...


class AnthropicProvider(BaseLLMProvider):
    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        client: _AnthropicClient | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self._client: Anthropic | _AnthropicClient | None = client
        self._owns_client = client is None
        self._async_client: AsyncAnthropic | None = None

    @property
    def client(self) -> Anthropic | _AnthropicClient:
        if self._client is None:
            self._client = Anthropic(api_key=self.api_key)
        return self._client

    @property
    def async_client(self) -> AsyncAnthropic:
        if self._async_client is None:
            self._async_client = AsyncAnthropic(api_key=self.api_key)
        return self._async_client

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

    async def acomplete(self, system: str, prompt: str, max_tokens: int, temperature: float) -> str:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
        }
        try:
            response = await self.async_client.messages.create(**kwargs)
        except anthropic.BadRequestError as exc:
            if "temperature" not in str(exc).lower():
                raise
            kwargs.pop("temperature")
            response = await self.async_client.messages.create(**kwargs)
        return "".join(block.text for block in response.content if block.type == "text")

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            self._client.close()
        if self._async_client is not None:
            await self._async_client.close()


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

    async def acomplete(self, system: str, prompt: str, max_tokens: int, temperature: float) -> str:
        return self.complete(system, prompt, max_tokens, temperature)


class OpenAICompatibleProvider(BaseLLMProvider):
    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: float = 60.0,
        client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._client = client
        self._async_client = async_client
        self._owns_client = client is None
        self._owns_async_client = async_client is None

    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=self.timeout_seconds)
        return self._client

    @property
    def async_client(self) -> httpx.AsyncClient:
        if self._async_client is None:
            self._async_client = httpx.AsyncClient(timeout=self.timeout_seconds)
        return self._async_client

    def complete(self, system: str, prompt: str, max_tokens: int, temperature: float) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        response = self.client.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
        )
        response.raise_for_status()
        data = response.json()
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            msg = "OpenAI-compatible response did not include choices[0].message.content"
            raise RuntimeError(msg) from exc
        return _content_to_text(content)

    async def acomplete(self, system: str, prompt: str, max_tokens: int, temperature: float) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        response = await self.async_client.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
        )
        response.raise_for_status()
        data = response.json()
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            msg = "OpenAI-compatible response did not include choices[0].message.content"
            raise RuntimeError(msg) from exc
        return _content_to_text(content)

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            self._client.close()
        if self._async_client is not None and self._owns_async_client:
            await self._async_client.aclose()


def get_provider(
    settings: object | None = None,
    *,
    llm_provider: str | None = None,
    anthropic_model: str | None = None,
    anthropic_api_key: str | None = None,
    openai_model: str | None = None,
    openai_base_url: str | None = None,
    openai_api_key: str | None = None,
    openai_timeout_seconds: float | None = None,
    mock_responses: Iterable[str] | None = None,
) -> BaseLLMProvider:
    settings = settings or get_settings()
    settings_any: Any = settings
    provider_name = normalize_provider_name(
        llm_provider or str(getattr(settings_any, "llm_provider", "anthropic"))
    )
    if provider_name == "mock":
        return MockLLMProvider(mock_responses)
    if provider_name == "pi":
        from sciquery.synthesis.pi import PiSynthesisProvider

        return PiSynthesisProvider(
            model=str(getattr(settings_any, "pi_model", "gpt-5.6-luna")),
            provider=str(getattr(settings_any, "pi_provider", "openai-codex")),
            thinking_level=str(getattr(settings_any, "pi_thinking_level", "high")),
            timeout_seconds=float(getattr(settings_any, "pi_timeout_seconds", 120.0)),
            pi_path=str(getattr(settings_any, "pi_path", "pi")),
        )
    if provider_name == "anthropic":
        model = anthropic_model or str(settings_any.anthropic_model)
        api_key = (
            anthropic_api_key
            if anthropic_api_key is not None
            else getattr(settings_any, "anthropic_api_key", None)
        )
        return AnthropicProvider(model=model, api_key=api_key)
    if provider_name in {"openai", "openai_compatible"}:
        model = openai_model or str(getattr(settings_any, "openai_model", "gpt-4o-mini"))
        base_url = openai_base_url or str(
            getattr(settings_any, "openai_base_url", "https://api.openai.com/v1")
        )
        api_key = (
            openai_api_key
            if openai_api_key is not None
            else getattr(settings_any, "openai_api_key", None)
        )
        timeout = (
            openai_timeout_seconds
            if openai_timeout_seconds is not None
            else float(getattr(settings_any, "openai_timeout_seconds", 60.0))
        )
        return OpenAICompatibleProvider(
            model=model,
            api_key=api_key,
            base_url=base_url,
            timeout_seconds=timeout,
        )
    msg = f"Unsupported LLM provider: {provider_name}"
    raise ValueError(msg)


def normalize_provider_name(provider_name: str) -> str:
    return provider_name.strip().lower().replace("-", "_")


# Backwards-compatible alias for existing importers.
_normalize_provider_name = normalize_provider_name


def _content_to_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)
    return str(content)
