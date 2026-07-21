from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Protocol, TypedDict, cast

import anthropic
import httpx
import pytest
from anthropic import Anthropic

from sciquery.synthesis.llm import (
    AnthropicProvider,
    MockLLMProvider,
    OpenAICompatibleProvider,
    _content_to_text,
    _normalize_provider_name,
    get_provider,
)

# ---------------------------------------------------------------------------
# AnthropicProvider
# ---------------------------------------------------------------------------


class _FakeMessages(Protocol):
    def create(self, **kwargs: object) -> object: ...


class _FakeAnthropicClient:
    def __init__(self, messages: _FakeMessages) -> None:
        self._messages = messages

    @property
    def messages(self) -> _FakeMessages:
        return self._messages

    def close(self) -> None:
        return None


def _bad_request(message: str) -> anthropic.BadRequestError:
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(400, request=request, json={"error": {"message": message}})
    return anthropic.BadRequestError(message, response=response, body=None)


def test_anthropic_provider_client_is_lazy_and_cached() -> None:
    provider = AnthropicProvider(model="claude-sonnet-5", api_key="k")
    client = provider.client
    assert client is provider.client
    assert isinstance(client, Anthropic)


def test_anthropic_provider_complete_joins_text_blocks_and_ignores_others() -> None:
    captured: dict[str, object] = {}

    class FakeMessages:
        def create(self, **kwargs: object) -> SimpleNamespace:
            captured.update(kwargs)
            return SimpleNamespace(
                content=[
                    SimpleNamespace(type="text", text="Hello "),
                    SimpleNamespace(type="tool_use", text="ignored"),
                    SimpleNamespace(type="text", text="world"),
                ]
            )

    provider = AnthropicProvider(
        model="m", api_key="k", client=_FakeAnthropicClient(FakeMessages())
    )

    result = provider.complete("SYS", "PROMPT", max_tokens=10, temperature=0.5)

    assert result == "Hello world"
    assert captured["system"] == "SYS"
    assert captured["temperature"] == 0.5
    assert captured["messages"] == [{"role": "user", "content": "PROMPT"}]


def test_anthropic_provider_retries_without_temperature_on_temperature_error() -> None:
    calls: list[dict[str, object]] = []

    class FakeMessages:
        def create(self, **kwargs: object) -> SimpleNamespace:
            calls.append(kwargs)
            if len(calls) == 1:
                raise _bad_request("temperature is not supported for this model")
            return SimpleNamespace(content=[SimpleNamespace(type="text", text="ok")])

    provider = AnthropicProvider(
        model="m", api_key="k", client=_FakeAnthropicClient(FakeMessages())
    )

    result = provider.complete("SYS", "PROMPT", max_tokens=10, temperature=0.7)

    assert result == "ok"
    assert len(calls) == 2
    assert "temperature" in calls[0]
    assert "temperature" not in calls[1]


def test_anthropic_provider_reraises_non_temperature_bad_request() -> None:
    class FakeMessages:
        def create(self, **kwargs: object) -> SimpleNamespace:
            raise _bad_request("invalid model name")

    provider = AnthropicProvider(
        model="m", api_key="k", client=_FakeAnthropicClient(FakeMessages())
    )

    with pytest.raises(anthropic.BadRequestError):
        provider.complete("SYS", "PROMPT", max_tokens=10, temperature=0.7)


# ---------------------------------------------------------------------------
# MockLLMProvider
# ---------------------------------------------------------------------------


def test_mock_provider_raises_when_scripted_responses_exhausted() -> None:
    provider = MockLLMProvider(["one"])
    provider.complete("s", "p", 10, 0.0)
    with pytest.raises(RuntimeError, match="no scripted responses left"):
        provider.complete("s", "p", 10, 0.0)


# ---------------------------------------------------------------------------
# OpenAICompatibleProvider
# ---------------------------------------------------------------------------


class _HttpCall(TypedDict):
    url: str
    headers: httpx.Headers
    json: dict[str, object]


class _FakeHttpxClient(httpx.Client):
    def __init__(self, payload: object, status_code: int = 200) -> None:
        self.payload = payload
        self.status_code = status_code
        self.calls: list[_HttpCall] = []
        super().__init__(transport=httpx.MockTransport(self._send))

    def _send(self, request: httpx.Request) -> httpx.Response:
        parsed = cast(object, json.loads(request.content))
        assert isinstance(parsed, dict)
        self.calls.append(
            {
                "url": str(request.url),
                "headers": request.headers,
                "json": cast(dict[str, object], parsed),
            }
        )
        return httpx.Response(self.status_code, request=request, json=self.payload)


def test_openai_compatible_client_is_lazy_and_cached() -> None:
    provider = OpenAICompatibleProvider(model="gpt-4o-mini")
    client = provider.client
    assert client is provider.client
    assert isinstance(client, httpx.Client)
    client.close()


def test_openai_compatible_complete_sends_expected_request_and_parses_string_content() -> None:
    fake = _FakeHttpxClient({"choices": [{"message": {"content": "hi there"}}]})
    provider = OpenAICompatibleProvider(
        model="gpt-4o-mini", api_key="sk-1", base_url="https://api.example.com/v1/", client=fake
    )

    result = provider.complete("SYS", "PROMPT", max_tokens=42, temperature=0.2)

    assert result == "hi there"
    call = fake.calls[0]
    assert call["url"] == "https://api.example.com/v1/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer sk-1"
    assert call["json"]["model"] == "gpt-4o-mini"
    assert call["json"]["messages"] == [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "PROMPT"},
    ]
    assert call["json"]["max_tokens"] == 42
    assert call["json"]["temperature"] == 0.2


def test_openai_compatible_complete_omits_auth_header_without_api_key() -> None:
    fake = _FakeHttpxClient({"choices": [{"message": {"content": "x"}}]})
    provider = OpenAICompatibleProvider(model="m", api_key=None, client=fake)

    provider.complete("s", "p", 10, 0.0)

    assert "Authorization" not in fake.calls[0]["headers"]


def test_openai_compatible_complete_parses_list_content_parts() -> None:
    fake = _FakeHttpxClient(
        {
            "choices": [
                {
                    "message": {
                        "content": [
                            {"type": "text", "text": "a"},
                            {"other": "ignored"},
                            {"type": "text", "text": "b"},
                        ]
                    }
                }
            ]
        }
    )
    provider = OpenAICompatibleProvider(model="m", client=fake)
    assert provider.complete("s", "p", 10, 0.0) == "ab"


def test_openai_compatible_complete_raises_on_malformed_response() -> None:
    fake = _FakeHttpxClient({"unexpected": "shape"})
    provider = OpenAICompatibleProvider(model="m", client=fake)
    with pytest.raises(RuntimeError, match="choices"):
        provider.complete("s", "p", 10, 0.0)


def test_openai_compatible_complete_raises_on_http_error_status() -> None:
    fake = _FakeHttpxClient({"error": "bad"}, status_code=500)
    provider = OpenAICompatibleProvider(model="m", client=fake)
    with pytest.raises(httpx.HTTPStatusError):
        provider.complete("s", "p", 10, 0.0)


# ---------------------------------------------------------------------------
# _content_to_text
# ---------------------------------------------------------------------------


def test_content_to_text_handles_string_list_and_fallback() -> None:
    assert _content_to_text("plain") == "plain"
    assert _content_to_text(["a", {"text": "b"}, {"other": 1}, 5]) == "ab"
    assert _content_to_text(None) == "None"
    assert _content_to_text(42) == "42"


# ---------------------------------------------------------------------------
# _normalize_provider_name
# ---------------------------------------------------------------------------


def test_normalize_provider_name_strips_case_and_dashes() -> None:
    assert _normalize_provider_name(" Openai-Compatible ") == "openai_compatible"


# ---------------------------------------------------------------------------
# get_provider
# ---------------------------------------------------------------------------


def test_get_provider_mock_branch_forwards_responses() -> None:
    provider = get_provider(SimpleNamespace(llm_provider="mock"), mock_responses=["r1"])
    assert isinstance(provider, MockLLMProvider)
    assert provider.complete("s", "p", 1, 0.0) == "r1"


def test_get_provider_anthropic_branch_uses_settings_and_explicit_overrides() -> None:
    settings = SimpleNamespace(
        llm_provider="anthropic", anthropic_model="claude-x", anthropic_api_key="from-settings"
    )
    provider = get_provider(settings)
    assert isinstance(provider, AnthropicProvider)
    assert provider.model == "claude-x"
    assert provider.api_key == "from-settings"

    overridden = get_provider(settings, anthropic_model="claude-override", anthropic_api_key="")
    assert isinstance(overridden, AnthropicProvider)
    assert overridden.model == "claude-override"
    assert overridden.api_key == ""  # explicit falsy override still wins over settings


def test_get_provider_openai_branch_uses_settings_and_explicit_overrides() -> None:
    settings = SimpleNamespace(
        llm_provider="openai",
        openai_model="gpt-x",
        openai_base_url="https://x.test/v1",
        openai_api_key="k",
        openai_timeout_seconds=5.0,
    )
    provider = get_provider(settings)
    assert isinstance(provider, OpenAICompatibleProvider)
    assert provider.model == "gpt-x"
    assert provider.base_url == "https://x.test/v1"
    assert provider.timeout_seconds == 5.0

    overridden = get_provider(settings, openai_timeout_seconds=0.0, openai_api_key="")
    assert isinstance(overridden, OpenAICompatibleProvider)
    assert overridden.timeout_seconds == 0.0  # explicit falsy override still wins
    assert overridden.api_key == ""


def test_get_provider_openai_compatible_alias_and_name_normalization() -> None:
    settings = SimpleNamespace(llm_provider="  OPENAI-COMPATIBLE  ")
    assert isinstance(get_provider(settings), OpenAICompatibleProvider)


def test_get_provider_llm_provider_kwarg_overrides_settings_attribute() -> None:
    settings = SimpleNamespace(llm_provider="anthropic", anthropic_model="ignored")
    provider = get_provider(settings, llm_provider="mock", mock_responses=["x"])
    assert isinstance(provider, MockLLMProvider)


def test_get_provider_unsupported_provider_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        get_provider(SimpleNamespace(llm_provider="not-a-real-provider"))


def test_get_provider_defaults_to_get_settings_when_none_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sciquery.synthesis.llm as llm_module

    monkeypatch.setattr(llm_module, "get_settings", lambda: SimpleNamespace(llm_provider="mock"))

    provider = llm_module.get_provider()

    assert isinstance(provider, MockLLMProvider)
