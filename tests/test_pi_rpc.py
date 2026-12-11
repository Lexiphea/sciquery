from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from sciquery.config import Settings
from sciquery.synthesis.chat_sources import ChatSourceRegistry, chat_worker_scope
from sciquery.synthesis.pi_rpc import (
    PiRpcChat,
    PiRpcChatPool,
    PiRpcCompletionProvider,
)

FAKE_PI = Path(__file__).parent / "fixtures" / "fake_pi_rpc.py"


async def _collect(chat: PiRpcChat | PiRpcChatPool, prompt: str) -> list[dict[str, str]]:
    return [event async for event in chat.stream(prompt)]


def _settings(tmp_path: Path) -> Settings:
    return Settings.model_validate({"pi_session_dir": str(tmp_path / "pi-sessions")})


def test_pi_rpc_uses_the_research_system_prompt(tmp_path: Path) -> None:
    command = PiRpcChat(_settings(tmp_path))._build_command()  # noqa: SLF001

    prompt = command[command.index("--system-prompt") + 1]
    assert "stop gathering evidence and answer" in prompt
    assert "parallel or synonymous variants" in prompt
    assert "every LaTeX expression in its own display-math block" in prompt


async def test_pi_rpc_normalizes_events_and_aggregates_text(tmp_path: Path) -> None:
    chat = PiRpcChat(_settings(tmp_path), command=[sys.executable, str(FAKE_PI)])
    try:
        events = await _collect(chat, "Explain the method")
    finally:
        await chat.close()

    assert [event["type"] for event in events] == [
        "session",
        "tool_start",
        "tool_result",
        "text_delta",
        "text_delta",
        "done",
    ]
    assert events[1] == {
        "type": "tool_start",
        "tool": "search_paper",
        "args_summary": '{"paper_id":"p1","query":"method"}',
    }
    assert events[-1]["text"] == "Grounded answer [S1]."


async def test_pi_rpc_timeout_aborts_and_respawns(tmp_path: Path) -> None:
    chat = PiRpcChat(_settings(tmp_path), command=[sys.executable, str(FAKE_PI)])
    try:
        await _collect(chat, "warmup")
        chat.timeout_seconds = 0.05
        events = await _collect(chat, "FAKE_TIMEOUT")
        assert events[-1]["type"] == "error"
        assert "timed out" in events[-1]["message"]
        assert chat._process is not None  # noqa: SLF001
        assert chat._process.returncode is None  # noqa: SLF001
    finally:
        await chat.close()


async def test_pi_rpc_respawns_after_process_death(tmp_path: Path) -> None:
    chat = PiRpcChat(_settings(tmp_path), command=[sys.executable, str(FAKE_PI)])
    try:
        await _collect(chat, "first")
        process = chat._process  # noqa: SLF001
        assert process is not None
        first_pid = process.pid
        process.kill()
        await process.wait()

        events = await _collect(chat, "second")
        assert events[-1] == {"type": "done", "text": "Grounded answer [S1]."}
        assert chat._process is not None  # noqa: SLF001
        assert chat._process.pid != first_pid  # noqa: SLF001
    finally:
        await chat.close()


async def test_pi_rpc_abandoned_stream_is_clean_before_next_request(tmp_path: Path) -> None:
    chat = PiRpcChat(_settings(tmp_path), command=[sys.executable, str(FAKE_PI)])
    first = chat.stream("FAKE_ABANDON")
    try:
        while True:
            event = await anext(first)
            if event["type"] == "text_delta":
                assert event["text"] == "abandoned-first "
                break
        first_process = chat._process  # noqa: SLF001
        await first.aclose()

        events = await _collect(chat, "second")
        assert [event.get("text") for event in events if event["type"] == "text_delta"] == [
            "Grounded ",
            "answer [S1].",
        ]
        assert chat._process is not first_process  # noqa: SLF001
    finally:
        await first.aclose()
        await chat.close()


async def test_pi_rpc_timeout_only_measures_pi_inactivity(tmp_path: Path) -> None:
    chat = PiRpcChat(_settings(tmp_path), command=[sys.executable, str(FAKE_PI)])
    events: list[dict[str, str]] = []
    try:
        await _collect(chat, "warmup")
        chat.timeout_seconds = 0.05
        async for event in chat.stream("slow consumer"):
            events.append(event)
            if event["type"] == "text_delta":
                await asyncio.sleep(0.1)
    finally:
        await chat.close()

    assert events[-1] == {"type": "done", "text": "Grounded answer [S1]."}


async def test_pi_rpc_discards_late_settled_before_next_request(tmp_path: Path) -> None:
    chat = PiRpcChat(_settings(tmp_path), command=[sys.executable, str(FAKE_PI)])
    try:
        first = await _collect(chat, "FAKE_LATE_SETTLED")
        second = await _collect(chat, "second")
    finally:
        await chat.close()

    assert first[-1] == {"type": "done", "text": "Grounded answer [S1]."}
    assert [event.get("text") for event in second if event["type"] == "text_delta"] == [
        "Grounded ",
        "answer [S1].",
    ]


async def test_pi_rpc_new_then_switch_session_uses_bare_follow_up(
    tmp_path: Path,
    monkeypatch,
) -> None:
    log_path = tmp_path / "commands.jsonl"
    monkeypatch.setenv("FAKE_PI_LOG", str(log_path))
    chat = PiRpcChat(_settings(tmp_path), command=[sys.executable, str(FAKE_PI)])
    try:
        first = await _collect(chat, "static context\n\nFirst question")
        session_id = next(event["session_id"] for event in first if event["type"] == "session")
        second = [
            event
            async for event in chat.stream(
                "Bare follow-up",
                session_id=session_id,
                recovery_prompt="recovery transcript",
            )
        ]
    finally:
        await chat.close()

    commands = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert [command["type"] for command in commands] == [
        "new_session",
        "get_state",
        "prompt",
        "switch_session",
        "prompt",
    ]
    assert commands[-1]["message"] == "Bare follow-up"
    assert not any(event["type"] == "session" for event in second)


async def test_pi_rpc_reseeds_when_switch_session_fails(
    tmp_path: Path,
    monkeypatch,
) -> None:
    log_path = tmp_path / "commands.jsonl"
    monkeypatch.setenv("FAKE_PI_LOG", str(log_path))
    chat = PiRpcChat(_settings(tmp_path), command=[sys.executable, str(FAKE_PI)])
    chat._session_files["broken"] = "/tmp/broken.jsonl"  # noqa: SLF001
    try:
        events = [
            event
            async for event in chat.stream(
                "Bare follow-up",
                session_id="broken",
                recovery_prompt="static context and recovered transcript",
            )
        ]
    finally:
        await chat.close()

    commands = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert [command["type"] for command in commands] == [
        "switch_session",
        "new_session",
        "get_state",
        "prompt",
    ]
    assert commands[-1]["message"] == "static context and recovered transcript"
    assert any(event["type"] == "session" for event in events)


async def test_pi_rpc_new_session_uses_first_prompt_not_recovery(
    tmp_path: Path,
    monkeypatch,
) -> None:
    log_path = tmp_path / "commands.jsonl"
    monkeypatch.setenv("FAKE_PI_LOG", str(log_path))
    chat = PiRpcChat(_settings(tmp_path), command=[sys.executable, str(FAKE_PI)])
    try:
        await _collect_with_options(
            chat,
            "static context and first question",
            recovery_prompt="should not be sent",
        )
    finally:
        await chat.close()

    commands = [json.loads(line) for line in log_path.read_text().splitlines()]
    prompt = next(command for command in commands if command["type"] == "prompt")
    assert prompt["message"] == "static context and first question"


async def test_pi_rpc_finds_session_file_after_restart(
    tmp_path: Path,
    monkeypatch,
) -> None:
    session_id = "persisted-session-id"
    session_dir = tmp_path / "pi-sessions" / "nested"
    session_dir.mkdir(parents=True)
    session_file = session_dir / f"prefix-{session_id}-suffix.jsonl"
    session_file.write_text("{}\n")
    log_path = tmp_path / "commands.jsonl"
    monkeypatch.setenv("FAKE_PI_LOG", str(log_path))
    chat = PiRpcChat(_settings(tmp_path), command=[sys.executable, str(FAKE_PI)])
    try:
        await _collect_with_options(chat, "Bare follow-up", session_id=session_id)
    finally:
        await chat.close()

    commands = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert [command["type"] for command in commands] == ["switch_session", "prompt"]
    assert commands[0]["sessionPath"] == str(session_file.resolve())


async def test_pi_rpc_pool_runs_concurrently_and_keeps_initial_workers_warm(
    tmp_path: Path,
) -> None:
    pool = PiRpcChatPool(
        _settings(tmp_path),
        command=[sys.executable, str(FAKE_PI)],
        max_workers=2,
        initial_workers=1,
        idle_seconds=0.05,
    )
    try:
        await pool.start()
        assert pool.worker_count == 1

        await asyncio.gather(
            _collect(pool, "FAKE_DELAY first"),
            _collect(pool, "FAKE_DELAY second"),
        )
        assert pool.worker_count == 2

        await asyncio.sleep(0.15)
        assert pool.worker_count == 1

        events = await _collect(pool, "after idle")
        assert events[-1] == {"type": "done", "text": "Grounded answer [S1]."}
    finally:
        await pool.close()


def test_pi_rpc_completion_provider_reuses_persistent_worker(tmp_path: Path) -> None:
    provider = PiRpcCompletionProvider(
        _settings(tmp_path),
        command=[sys.executable, str(FAKE_PI)],
    )
    try:
        first = provider.complete("system", "first", max_tokens=10, temperature=0.0)
        second = provider.complete("system", "second", max_tokens=10, temperature=0.0)

        assert first == "Grounded answer [S1]."
        assert second == "Grounded answer [S1]."
        assert provider.pool.worker_count == 1
    finally:
        provider.close()


def test_chat_source_registry_routes_concurrent_pi_workers() -> None:
    registry = ChatSourceRegistry()
    registry.create("conversation-a")
    registry.create("conversation-b")
    with chat_worker_scope("worker-a"):
        registry.activate("conversation-a")
    with chat_worker_scope("worker-b"):
        registry.activate("conversation-b")

    source_a = registry.register_active([{"paper_id": "p1", "chunk_id": "a"}], worker_id="worker-a")
    source_b = registry.register_active([{"paper_id": "p2", "chunk_id": "b"}], worker_id="worker-b")

    assert source_a[0]["source_id"] == "S1"
    assert source_b[0]["source_id"] == "S1"
    assert registry.active_token_for("worker-a") == "conversation-a"
    assert registry.active_token_for("worker-b") == "conversation-b"


async def _collect_with_options(
    chat: PiRpcChat,
    prompt: str,
    **options,
) -> list[dict[str, str]]:
    return [event async for event in chat.stream(prompt, **options)]
