"""Direct ``pi`` CLI synthesis adapter.

This replaces the spec's Pi/ACP Node gateway with a simpler, isolated
subprocess call to the locally installed ``pi`` CLI (user decision). The adapter
runs ``pi`` non-interactively in JSON mode with every isolation flag on -- no
tools, extensions, skills, context files, or persisted session -- so an
untrusted evidence document can never trigger a tool, read the filesystem, or
persist state (SEC-003 / PROMPT-INJECTION-DEFENSE.md, defense layer 2).

The subprocess transport is injectable so tests exercise the argv/parse contract
with golden fixtures and never require a live login (CI stays offline).
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import tempfile
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass

from sciquery.errors import ComponentUnavailable
from sciquery.synthesis.base import BaseLLMProvider

# Strict isolation flags asserted by tests. Order is stable for golden argv.
ISOLATION_FLAGS = (
    "-p",
    "--mode",
    "json",
    "--no-tools",
    "--no-extensions",
    "--no-skills",
    "--no-context-files",
    "--no-session",
)


@dataclass
class PiResult:
    returncode: int
    stdout: str
    stderr: str


PiTransport = Callable[[list[str], str | None, float], PiResult]


def _default_transport(argv: list[str], stdin: str | None, timeout: float) -> PiResult:
    # An empty, non-repository cwd (defense in depth: nothing to read/expose).
    with tempfile.TemporaryDirectory(prefix="sciquery-pi-") as sandbox:
        process = subprocess.Popen(  # noqa: S603 - argv is fully constructed, no shell
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=sandbox,
            start_new_session=os.name == "posix",
        )
        try:
            stdout, stderr = process.communicate(stdin, timeout=timeout)
        except subprocess.TimeoutExpired:
            _stop_process_sync(process)
            raise
    return PiResult(process.returncode, stdout, stderr)


class PiSynthesisProvider(BaseLLMProvider):
    """Text-completion provider backed by the local ``pi`` CLI."""

    def __init__(
        self,
        *,
        model: str = "gpt-5.6-luna",
        provider: str = "openai-codex",
        thinking_level: str = "high",
        timeout_seconds: float = 120.0,
        pi_path: str = "pi",
        transport: PiTransport | None = None,
    ) -> None:
        self.model = model
        self.provider = provider
        self.thinking_level = thinking_level
        self.timeout_seconds = timeout_seconds
        self.pi_path = pi_path
        self._transport = transport or _default_transport

    def build_argv(self, system: str, prompt: str) -> list[str]:
        """Construct the fully-isolated ``pi`` argv (single source of truth)."""

        return [
            self.pi_path,
            *ISOLATION_FLAGS,
            "--provider",
            self.provider,
            "--model",
            self.model,
            "--thinking",
            self.thinking_level,
            "--system-prompt",
            system,
            prompt,
        ]

    async def acomplete(self, system: str, prompt: str, max_tokens: int, temperature: float) -> str:
        if self._transport is not _default_transport:
            return await super().acomplete(system, prompt, max_tokens, temperature)
        argv = self.build_argv(system, prompt)
        try:
            with tempfile.TemporaryDirectory(prefix="sciquery-pi-") as sandbox:
                process = await asyncio.create_subprocess_exec(  # noqa: S603
                    *argv,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=sandbox,
                    start_new_session=os.name == "posix",
                )
                try:
                    stdout, stderr = await asyncio.wait_for(
                        process.communicate(), timeout=self.timeout_seconds
                    )
                except asyncio.CancelledError:
                    await asyncio.shield(_stop_process(process))
                    raise
                except TimeoutError as exc:
                    await _stop_process(process)
                    raise ComponentUnavailable(
                        f"pi synthesis timed out after {self.timeout_seconds:.0f}s."
                    ) from exc
        except FileNotFoundError as exc:
            raise ComponentUnavailable(
                "pi CLI not found; install pi or set SCIQUERY_LLM_PROVIDER to another provider."
            ) from exc
        result = PiResult(process.returncode or 0, stdout.decode(), stderr.decode())
        return _parse_result(result)

    def complete(self, system: str, prompt: str, max_tokens: int, temperature: float) -> str:
        # pi abstracts provider sampling params (PROMPT-SPEC.md); max_tokens and
        # temperature are recorded upstream but not passed on the CLI.
        argv = self.build_argv(system, prompt)
        try:
            result = self._transport(argv, None, self.timeout_seconds)
        except subprocess.TimeoutExpired as exc:  # total timeout: fail closed
            raise ComponentUnavailable(
                f"pi synthesis timed out after {self.timeout_seconds:.0f}s."
            ) from exc
        except FileNotFoundError as exc:  # pi not installed
            raise ComponentUnavailable(
                "pi CLI not found; install pi or set SCIQUERY_LLM_PROVIDER to another provider."
            ) from exc

        return _parse_result(result)


def _parse_result(result: PiResult) -> str:
    if result.returncode != 0:
        raise ComponentUnavailable(
            "pi synthesis failed (exit "
            f"{result.returncode}); check `pi` auth with `pi --list-models`."
        )
    text = parse_pi_output(result.stdout)
    if not text:
        raise ComponentUnavailable("pi returned no assistant text.")
    return text


async def _stop_process(process: asyncio.subprocess.Process) -> None:
    _signal_process(process, signal.SIGTERM)
    if process.returncode is None:
        try:
            await asyncio.wait_for(process.wait(), timeout=1.0)
        except TimeoutError:
            pass
    if os.name == "posix":
        _signal_process(process, signal.SIGKILL)
    elif process.returncode is None:
        _signal_process(process, signal.SIGKILL)
    if process.returncode is None:
        await process.wait()
    with suppress(Exception):
        await process.communicate()


def _stop_process_sync(process: subprocess.Popen[str]) -> None:
    _signal_process_sync(process, signal.SIGTERM)
    try:
        process.communicate(timeout=1.0)
    except subprocess.TimeoutExpired:
        pass
    if os.name == "posix" or process.poll() is None:
        _signal_process_sync(process, signal.SIGKILL)
    if process.poll() is None:
        process.wait()


def _signal_process_sync(process: subprocess.Popen[str], sig: signal.Signals) -> None:
    with suppress(ProcessLookupError):
        if os.name == "posix":
            os.killpg(process.pid, sig)
        elif sig == signal.SIGTERM:
            process.terminate()
        else:
            process.kill()


def _signal_process(process: asyncio.subprocess.Process, sig: signal.Signals) -> None:
    with suppress(ProcessLookupError):
        if os.name == "posix":
            os.killpg(process.pid, sig)
        elif sig == signal.SIGTERM:
            process.terminate()
        else:
            process.kill()


def parse_pi_output(stdout: str) -> str:
    """Extract assistant text from ``pi --mode json`` (JSONL) output.

    ``pi`` streams newline-delimited event objects. The final answer is the last
    ``message_end`` event whose message role is ``assistant``; its ``content``
    array carries ``text`` blocks. We fall back to the ``agent_end`` transcript.
    """

    assistant_text: str | None = None
    fallback: str | None = None
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        event_type = event.get("type")
        if event_type == "message_end":
            text = _assistant_text(event.get("message"))
            if text:
                assistant_text = text
        elif event_type == "agent_end":
            for message in reversed(event.get("messages") or []):
                text = _assistant_text(message)
                if text:
                    fallback = text
                    break
    return (assistant_text or fallback or "").strip()


def _assistant_text(message: object) -> str | None:
    if not isinstance(message, dict) or message.get("role") != "assistant":
        return None
    parts = [
        block.get("text", "")
        for block in message.get("content", [])
        if isinstance(block, dict) and block.get("type") == "text"
    ]
    joined = "".join(parts).strip()
    return joined or None
