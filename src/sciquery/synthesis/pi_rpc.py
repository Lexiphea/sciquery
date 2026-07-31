from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import time
from collections import deque
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

from sciquery.config import Settings

logger = logging.getLogger(__name__)
PromptValue = str | None | Callable[[], str | None]
Callback = Callable[[], Awaitable[None] | None]


class PiRpcChat:
    def __init__(
        self,
        settings: Settings,
        *,
        command: Sequence[str] | None = None,
        internal_token: str | None = None,
    ) -> None:
        self.settings = settings
        self.timeout_seconds = max(180.0, settings.pi_timeout_seconds)
        self._command = list(command) if command is not None else self._build_command()
        self._process: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self._buffer = b""
        self._pending: deque[dict[str, Any]] = deque()
        self._command_id = 0
        self._internal_token = internal_token or secrets.token_urlsafe(32)
        self._warned_internal_port = False
        self._session_files: dict[str, str] = {}

    def _build_command(self) -> list[str]:
        command = [
            self.settings.pi_path,
            "--mode",
            "rpc",
            "--session-dir",
            os.path.abspath(self.settings.pi_session_dir),
            "--no-context-files",
            "--no-skills",
            "--no-prompt-templates",
            "--no-extensions",
            "--no-builtin-tools",
            "-e",
            os.path.abspath(self.settings.pi_chat_extension_path),
        ]
        web_access_path = self.settings.pi_web_access_extension_path
        if web_access_path is not None and web_access_path.is_file():
            command += ["-e", str(web_access_path)]
        command += [
            "--provider",
            self.settings.pi_provider,
            "--model",
            self.settings.pi_model,
            "--thinking",
            self.settings.pi_thinking_level,
        ]
        return command

    async def stream(
        self,
        prompt: str | Callable[[], str],
        *,
        session_id: str | None | Callable[[], str | None] = None,
        recovery_prompt: PromptValue = None,
        on_acquired: Callback | None = None,
        on_released: Callback | None = None,
    ) -> AsyncGenerator[dict[str, str], None]:
        operation_id = secrets.token_hex(8)
        queued_at = time.perf_counter()
        async with self._lock:
            started_at = time.perf_counter()
            logger.info(
                "pi_chat_started",
                extra={
                    "operation_id": operation_id,
                    "queue_wait_ms": round((started_at - queued_at) * 1000, 3),
                },
            )
            completed = False
            cleaned = False
            try:
                if on_acquired is not None:
                    await _run_callback(on_acquired)
                await self._ensure_process()
                self._pending.clear()
                resolved_prompt = _resolve(prompt)
                if resolved_prompt is None:
                    raise RuntimeError("pi chat prompt is unavailable")
                active_prompt, active_session_id = await self._prepare_session(
                    resolved_prompt,
                    session_id=_resolve(session_id),
                    recovery_prompt=_resolve(recovery_prompt),
                )
                if active_session_id is not None:
                    yield {"type": "session", "session_id": active_session_id}
                await self._send_and_wait({"type": "prompt", "message": active_prompt})
                async for event in self._stream_events(operation_id):
                    if event.get("type") == "done":
                        completed = True
                    yield event
            except TimeoutError:
                await self._abort_and_restart()
                cleaned = True
                yield {
                    "type": "error",
                    "message": f"pi chat timed out after {self.timeout_seconds:.0f}s",
                }
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - subprocess failures become stream events
                await self._abort_and_restart()
                cleaned = True
                yield {"type": "error", "message": str(exc) or "pi chat failed"}
            finally:
                try:
                    if not completed and not cleaned:
                        await self._abort_and_restart()
                finally:
                    if on_released is not None:
                        await _run_callback(on_released)
                    logger.info(
                        "pi_chat_finished",
                        extra={
                            "operation_id": operation_id,
                            "duration_ms": round((time.perf_counter() - started_at) * 1000, 3),
                            "completed": completed,
                        },
                    )

    async def _prepare_session(
        self,
        prompt: str,
        *,
        session_id: str | None,
        recovery_prompt: str | None,
    ) -> tuple[str, str | None]:
        if session_id is not None:
            session_path = self._find_session_path(session_id)
            if session_path is not None:
                try:
                    await self._send_and_wait(
                        {"type": "switch_session", "sessionPath": session_path},
                        discard_events=True,
                    )
                    return prompt, None
                except RuntimeError:
                    logger.warning("Unable to switch to pi session %s; reseeding", session_id)
            new_session_id = await self._new_session()
            return recovery_prompt or prompt, new_session_id
        new_session_id = await self._new_session()
        return prompt, new_session_id

    async def _new_session(self) -> str:
        await self._send_and_wait({"type": "new_session"}, discard_events=True)
        response = await self._send_and_wait({"type": "get_state"}, discard_events=True)
        data = response.get("data")
        if not isinstance(data, dict) or not data.get("sessionId"):
            raise RuntimeError("pi get_state did not return a session id")
        session_id = str(data["sessionId"])
        session_file = data.get("sessionFile")
        if session_file:
            self._session_files[session_id] = str(session_file)
        return session_id

    def _find_session_path(self, session_id: str) -> str | None:
        cached = self._session_files.get(session_id)
        if cached is not None:
            return cached
        session_dir = Path(self.settings.pi_session_dir)
        for path in session_dir.rglob("*.jsonl"):
            if session_id not in path.name:
                continue
            self._session_files[session_id] = str(path.resolve())
            return self._session_files[session_id]
        return None

    async def _stream_events(self, operation_id: str) -> AsyncGenerator[dict[str, str], None]:
        text_parts: list[str] = []
        awaiting_settled = False
        tool_starts: dict[str, float] = {}
        while True:
            if awaiting_settled and await self._settled_after_agent_end():
                yield {"type": "done", "text": "".join(text_parts)}
                return
            event = await self._next_event()
            event_type = event.get("type")
            if event_type == "message_update":
                update = event.get("assistantMessageEvent")
                if isinstance(update, dict) and update.get("type") == "text_delta":
                    delta = str(update.get("delta") or "")
                    if delta:
                        text_parts.append(delta)
                        yield {"type": "text_delta", "text": delta}
            elif event_type == "tool_execution_start":
                args = event.get("args")
                tool = str(event.get("toolName") or "tool")
                tool_id = str(event.get("toolCallId") or tool)
                tool_starts[tool_id] = time.perf_counter()
                logger.info(
                    "pi_tool_started",
                    extra={"operation_id": operation_id, "tool": tool},
                )
                yield {
                    "type": "tool_start",
                    "tool": tool,
                    "args_summary": _compact_json(args),
                }
            elif event_type == "tool_execution_end":
                tool = str(event.get("toolName") or "tool")
                tool_id = str(event.get("toolCallId") or tool)
                tool_started_at = tool_starts.pop(tool_id, None)
                logger.info(
                    "pi_tool_finished",
                    extra={
                        "operation_id": operation_id,
                        "tool": tool,
                        "succeeded": not bool(event.get("isError")),
                        "duration_ms": round((time.perf_counter() - tool_started_at) * 1000, 3)
                        if tool_started_at is not None
                        else None,
                    },
                )
                yield {"type": "tool_result", "tool": tool}
            elif event_type == "agent_settled":
                yield {"type": "done", "text": "".join(text_parts)}
                return
            elif event_type == "agent_end" and not event.get("willRetry"):
                awaiting_settled = True
            elif event_type in {"agent_start", "auto_retry_start"}:
                awaiting_settled = False
            elif event_type == "auto_retry_end" and event.get("success") is False:
                yield {
                    "type": "error",
                    "message": str(event.get("finalError") or "pi chat failed after retries"),
                }
                return
            elif event_type == "extension_error":
                yield {
                    "type": "error",
                    "message": str(event.get("error") or "pi chat extension failed"),
                }
                return

    async def _settled_after_agent_end(self) -> bool:
        try:
            event = await asyncio.wait_for(self._next_event(), timeout=0.25)
        except TimeoutError:
            return True
        self._pending.appendleft(event)
        return False

    async def _ensure_process(self) -> None:
        if self._process is not None and self._process.returncode is None:
            return
        await self._spawn()

    async def _spawn(self) -> None:
        if not 1 <= self.settings.internal_port <= 65535:
            raise ValueError("SCIQUERY_INTERNAL_PORT must be between 1 and 65535")
        if not self._warned_internal_port:
            logger.warning(
                "pi RPC chat tool callbacks target http://127.0.0.1:%s; set "
                "SCIQUERY_INTERNAL_PORT if the API is served on a different port",
                self.settings.internal_port,
            )
            self._warned_internal_port = True
        Path(self.settings.pi_session_dir).mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["SCIQUERY_INTERNAL_URL"] = f"http://127.0.0.1:{self.settings.internal_port}"
        env["SCIQUERY_INTERNAL_TOKEN"] = self._internal_token
        self._process = await asyncio.create_subprocess_exec(
            *self._command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            env=env,
        )
        self._buffer = b""
        self._pending.clear()

    async def _send_and_wait(
        self,
        command: dict[str, object],
        *,
        discard_events: bool = False,
    ) -> dict[str, Any]:
        self._command_id += 1
        command_id = f"sciquery-{self._command_id}"
        await self._send({"id": command_id, **command})
        while True:
            event = await self._read_json_with_timeout()
            if event.get("type") == "response" and event.get("id") == command_id:
                if not event.get("success"):
                    raise RuntimeError(str(event.get("error") or "pi rejected the command"))
                return event
            if not discard_events:
                self._pending.append(event)

    async def _send(self, command: dict[str, object]) -> None:
        process = self._process
        if process is None or process.returncode is not None or process.stdin is None:
            raise RuntimeError("pi RPC process is not running")
        process.stdin.write(json.dumps(command, separators=(",", ":")).encode() + b"\n")
        await process.stdin.drain()

    async def _next_event(self) -> dict[str, Any]:
        if self._pending:
            return self._pending.popleft()
        return await self._read_json_with_timeout()

    async def _read_json_with_timeout(self) -> dict[str, Any]:
        return await asyncio.wait_for(self._read_json(), timeout=self.timeout_seconds)

    async def _read_json(self) -> dict[str, Any]:
        process = self._process
        if process is None or process.stdout is None:
            raise RuntimeError("pi RPC process is not running")
        while True:
            newline = self._buffer.find(b"\n")
            if newline >= 0:
                raw = self._buffer[:newline]
                self._buffer = self._buffer[newline + 1 :]
                if raw.endswith(b"\r"):
                    raw = raw[:-1]
                try:
                    event = json.loads(raw)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                if isinstance(event, dict):
                    return event
                continue
            chunk = await process.stdout.read(4096)
            if not chunk:
                if self._buffer:
                    raw, self._buffer = self._buffer.removesuffix(b"\r"), b""
                    try:
                        event = json.loads(raw)
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        event = None
                    if isinstance(event, dict):
                        return event
                raise RuntimeError("pi RPC process exited unexpectedly")
            self._buffer += chunk

    async def _send_abort(self) -> None:
        with suppress(Exception):
            await self._send({"type": "abort"})

    async def _abort_and_restart(self) -> None:
        await self._send_abort()
        await self._restart()

    async def _restart(self) -> None:
        await self._terminate()
        with suppress(Exception):
            await self._spawn()

    async def _terminate(self) -> None:
        process, self._process = self._process, None
        self._buffer = b""
        self._pending.clear()
        if process is None or process.returncode is not None:
            return
        process.terminate()
        try:
            await asyncio.wait_for(process.wait(), timeout=2.0)
        except TimeoutError:
            process.kill()
            await process.wait()

    async def close(self) -> None:
        async with self._lock:
            await self._terminate()


def _compact_json(value: object) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        return "{}"


def _resolve(value: PromptValue) -> str | None:
    return value() if callable(value) else value


async def _run_callback(callback: Callback) -> None:
    result = callback()
    if result is not None:
        await result
