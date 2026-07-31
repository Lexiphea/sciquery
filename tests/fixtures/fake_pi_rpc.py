from __future__ import annotations

import json
import os
import sys
import time


def emit(event: dict[str, object]) -> None:
    sys.stdout.write(json.dumps(event, separators=(",", ":")) + "\n")
    sys.stdout.flush()


session_number = 0
session_id = ""
session_file = ""
late_settled = False
for raw in sys.stdin:
    command = json.loads(raw)
    if log_path := os.environ.get("FAKE_PI_LOG"):
        with open(log_path, "a", encoding="utf-8") as log:
            log.write(json.dumps(command, separators=(",", ":")) + "\n")
    command_type = command.get("type")
    if late_settled and command_type in {"new_session", "switch_session"}:
        emit({"type": "agent_settled"})
        late_settled = False
    if command_type == "new_session":
        session_number += 1
        session_id = f"fake-session-{session_number}"
        session_file = f"/tmp/2026-01-01T00-00-00-000Z_{session_id}.jsonl"
        emit(
            {
                "id": command.get("id"),
                "type": "response",
                "command": "new_session",
                "success": True,
            }
        )
    elif command_type == "get_state":
        emit(
            {
                "id": command.get("id"),
                "type": "response",
                "command": "get_state",
                "success": True,
                "data": {"sessionId": session_id, "sessionFile": session_file},
            }
        )
    elif command_type == "switch_session":
        broken = "broken" in str(command.get("sessionPath"))
        emit(
            {
                "id": command.get("id"),
                "type": "response",
                "command": "switch_session",
                "success": not broken,
                "error": "session is corrupt" if broken else None,
            }
        )
    elif command_type == "prompt":
        emit(
            {
                "id": command.get("id"),
                "type": "response",
                "command": "prompt",
                "success": True,
            }
        )
        if "FAKE_TIMEOUT" in str(command.get("message")):
            time.sleep(60)
            continue
        if "FAKE_DELAY" in str(command.get("message")):
            time.sleep(0.15)
        sys.stdout.write("not-json\n")
        emit({"type": "agent_start"})
        emit(
            {
                "type": "tool_execution_start",
                "toolCallId": "call-1",
                "toolName": "search_paper",
                "args": {"paper_id": "p1", "query": "method"},
            }
        )
        emit(
            {
                "type": "tool_execution_end",
                "toolCallId": "call-1",
                "toolName": "search_paper",
                "result": {"content": [{"type": "text", "text": "{}"}]},
                "isError": False,
            }
        )
        deltas = (
            ("abandoned-first ", "stale-first [S1].")
            if "FAKE_ABANDON" in str(command.get("message"))
            else ("Grounded ", "answer [S1].")
        )
        for delta in deltas:
            emit(
                {
                    "type": "message_update",
                    "assistantMessageEvent": {"type": "text_delta", "delta": delta},
                }
            )
        emit({"type": "message_end", "message": {"role": "assistant"}})
        emit({"type": "agent_end", "messages": [], "willRetry": False})
        if "FAKE_LATE_SETTLED" in str(command.get("message")):
            late_settled = True
        else:
            emit({"type": "agent_settled"})
    elif command_type == "abort":
        emit({"type": "response", "command": "abort", "success": True})
