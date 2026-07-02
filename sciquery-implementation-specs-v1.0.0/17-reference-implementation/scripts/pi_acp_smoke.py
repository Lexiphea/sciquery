#!/usr/bin/env python3
"""Smoke-test the local gateway without exposing subscription credentials.

The gateway defaults to fake mode. For a live test, configure Pi interactively,
start the gateway with AGENT_FAKE=false, and run this only on a trusted machine.
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.request


def request(url: str, token: str, payload: dict[str, object]) -> dict[str, object]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/generate",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as response:  # noqa: S310 - explicit trusted local URL
        return json.load(response)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=os.getenv("AGENT_GATEWAY_URL", "http://127.0.0.1:8787"))
    parser.add_argument("--token", default=os.getenv("AGENT_GATEWAY_TOKEN", "replace-me"))
    args = parser.parse_args()
    result = request(
        args.url,
        args.token,
        {
            "request_id": "smoke-001",
            "system_prompt": "Return only a compact JSON object.",
            "user_prompt": "State that this is a SciQuery gateway smoke test.",
            "timeout_ms": 25000,
        },
    )
    assert result.get("text"), result
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
