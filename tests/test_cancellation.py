from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from threading import Event

import httpx
import pytest
from starlette.responses import StreamingResponse
from starlette.types import Message, Scope

from sciquery.errors import ComponentUnavailable
from sciquery.retrieval.base import (
    ModePolicy,
    RetrievalMode,
    RetrievalReport,
    RetrievedItem,
)
from sciquery.retrieval.service import RetrievalCancelled, Retriever
from sciquery.synthesis.base import BaseLLMProvider
from sciquery.synthesis.chat import _retrieve_async, chat_events
from sciquery.synthesis.llm import OpenAICompatibleProvider
from sciquery.synthesis.pi import PiSynthesisProvider


class _BlockingAsyncProvider(BaseLLMProvider):
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()

    def complete(self, system: str, prompt: str, max_tokens: int, temperature: float) -> str:
        raise AssertionError("streaming chat must use the async provider boundary")

    async def acomplete(self, system: str, prompt: str, max_tokens: int, temperature: float) -> str:
        del system, prompt, max_tokens, temperature
        self.started.set()
        try:
            await asyncio.Event().wait()
        finally:
            self.cancelled.set()
        raise AssertionError("unreachable")


class _SyncOnlyProvider(BaseLLMProvider):
    def complete(self, system: str, prompt: str, max_tokens: int, temperature: float) -> str:
        del system, prompt, max_tokens, temperature
        return '{"action":"answer","text":"done","citations":[]}'


class _CooperativeRetriever:
    def __init__(self) -> None:
        self.started = Event()
        self.stopped = Event()
        self.cancel_signal: Event | None = None

    def retrieve(self, query: str, **kwargs: object) -> list[RetrievedItem]:
        del query, kwargs
        raise AssertionError("cancellable capability should be preferred")

    def retrieve_cancellable(
        self,
        query: str,
        mode: RetrievalMode,
        top_k: int = 10,
        filters: dict | None = None,
        max_hops: int = 2,
        policy: ModePolicy | None = None,
        *,
        cancel_event: Event,
    ) -> list[RetrievedItem]:
        del query, mode, top_k, filters, max_hops, policy
        self.cancel_signal = cancel_event
        self.started.set()
        cancel_event.wait(timeout=2)
        if cancel_event.is_set():
            self.stopped.set()
            raise RetrievalCancelled("retrieval cancelled")
        raise AssertionError("cancellation signal was not set")


@pytest.mark.asyncio
async def test_fallback_chat_disconnect_cancels_an_inflight_async_provider() -> None:
    provider = _BlockingAsyncProvider()
    events = chat_events(
        paper={"paper_id": "p1", "title": "Paper"},
        messages=[{"role": "user", "content": "question"}],
        top_k=4,
        retriever=object(),
        provider=provider,
        metadata_lookup=lambda _paper_id: None,
    )
    response = StreamingResponse(
        (f"event: {event}\ndata: {payload}\n\n" async for event, payload in events),
        media_type="text/event-stream",
    )
    disconnect = asyncio.Event()
    receive_count = 0

    async def receive() -> Message:
        nonlocal receive_count
        receive_count += 1
        if receive_count == 1:
            return {"type": "http.request", "body": b"", "more_body": False}
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(_message: Message) -> None:
        return None

    scope: Scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/chat/stream",
        "raw_path": b"/chat/stream",
        "query_string": b"",
        "root_path": "",
        "headers": [],
        "client": ("test", 1),
        "server": ("test", 80),
    }
    response_task = asyncio.create_task(response(scope, receive, send))
    await asyncio.wait_for(provider.started.wait(), timeout=1)

    disconnect.set()
    await asyncio.wait_for(response_task, timeout=1)

    await asyncio.wait_for(provider.cancelled.wait(), timeout=1)


@pytest.mark.asyncio
async def test_fallback_chat_keeps_sync_only_provider_compatibility() -> None:
    events = [
        event
        async for event in chat_events(
            paper={"paper_id": "p1", "title": "Paper"},
            messages=[{"role": "user", "content": "question"}],
            top_k=4,
            retriever=object(),
            provider=_SyncOnlyProvider(),
            metadata_lookup=lambda _paper_id: None,
        )
    ]

    assert [name for name, _payload in events] == ["status", "status", "answer", "done"]


@pytest.mark.asyncio
async def test_openai_compatible_provider_cancels_its_http_request() -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def handler(_request: httpx.Request) -> httpx.Response:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()
        raise AssertionError("unreachable")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAICompatibleProvider(model="test", async_client=client)
        pending = asyncio.create_task(provider.acomplete("system", "prompt", 10, 0.0))
        await asyncio.wait_for(started.wait(), timeout=1)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        await asyncio.wait_for(cancelled.wait(), timeout=1)


@pytest.mark.asyncio
async def test_provider_closes_only_internally_owned_async_clients() -> None:
    owned_provider = OpenAICompatibleProvider(model="test")
    owned_client = owned_provider.async_client
    await owned_provider.aclose()
    assert owned_client.is_closed

    def unused_handler(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request expected")

    injected_client = httpx.AsyncClient(transport=httpx.MockTransport(unused_handler))
    injected_provider = OpenAICompatibleProvider(model="test", async_client=injected_client)
    await injected_provider.aclose()
    assert not injected_client.is_closed
    await injected_client.aclose()


@pytest.mark.asyncio
@pytest.mark.skipif(os.name != "posix", reason="process-group cancellation is POSIX-specific")
async def test_pi_provider_cancellation_terminates_child_processes(tmp_path: Path) -> None:
    executable = tmp_path / "fake-pi"
    pid_file = executable.with_suffix(".pid")
    executable.write_text(
        "#!/usr/bin/env python3\n"
        "import pathlib, subprocess, time\n"
        "child = subprocess.Popen(['sleep', '60'])\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(child.pid))\n"
        "time.sleep(60)\n"
    )
    executable.chmod(0o755)
    provider = PiSynthesisProvider(pi_path=str(executable), timeout_seconds=10)
    pending = asyncio.create_task(provider.acomplete("system", "prompt", 10, 0.0))
    deadline = asyncio.get_running_loop().time() + 5.0
    while asyncio.get_running_loop().time() < deadline:
        if pid_file.exists():
            break
        await asyncio.sleep(0.05)
    assert pid_file.exists()
    child_pid = int(pid_file.read_text())

    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending

    for _ in range(100):
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            break
        await asyncio.sleep(0.01)
    else:
        pytest.fail("Pi child process survived cancellation")


@pytest.mark.skipif(os.name != "posix", reason="process-group cancellation is POSIX-specific")
def test_pi_provider_timeout_kills_children_that_ignore_termination(tmp_path: Path) -> None:
    executable = tmp_path / "stubborn-pi"
    pid_file = executable.with_suffix(".pid")
    child_code = (
        "import os, pathlib, signal, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); "
        "time.sleep(60)"
    )
    executable.write_text(
        "#!/usr/bin/env python3\n"
        "import pathlib, subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', {child_code!r}], "
        "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
        f"target = {str(pid_file)!r}\n"
        "while not pathlib.Path(target).exists(): time.sleep(0.01)\n"
        "time.sleep(60)\n"
    )
    executable.chmod(0o755)
    provider = PiSynthesisProvider(pi_path=str(executable), timeout_seconds=1.0)

    with pytest.raises(ComponentUnavailable, match="timed out"):
        provider.complete("system", "prompt", 10, 0.0)

    child_pid = int(pid_file.read_text())
    for _ in range(100):
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.01)
    else:
        pytest.fail("Pi child process survived timeout")


@pytest.mark.asyncio
async def test_parallel_channel_wait_stops_promptly_after_cancellation() -> None:
    retriever = object.__new__(Retriever)
    retriever.parallel_channels = True
    started = Event()
    release = Event()
    cancel_event = Event()

    def slow_channel() -> list[RetrievedItem]:
        started.set()
        release.wait(timeout=2)
        return []

    pending = asyncio.create_task(
        asyncio.to_thread(
            retriever._run_channels,  # noqa: SLF001
            {"slow": slow_channel},
            RetrievalReport(),
            cancel_event=cancel_event,
        )
    )
    assert await asyncio.to_thread(started.wait, 1)
    cancel_event.set()
    try:
        with pytest.raises(RetrievalCancelled):
            await asyncio.wait_for(pending, timeout=0.3)
    finally:
        release.set()


@pytest.mark.asyncio
async def test_async_retrieval_sets_cooperative_cancel_signal() -> None:
    retriever = _CooperativeRetriever()
    pending = asyncio.create_task(
        _retrieve_async(retriever, "query", mode=RetrievalMode.ablation_no_graph, top_k=4)
    )
    assert await asyncio.to_thread(retriever.started.wait, 1)

    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending

    assert retriever.cancel_signal is not None
    assert retriever.cancel_signal.is_set()
    assert await asyncio.to_thread(retriever.stopped.wait, 1)
