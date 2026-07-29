#!/usr/bin/env python3
"""Live Docker/RQ ingestion and webhook smoke test.

Run ``receive`` inside the Compose smoke service and ``verify`` from the host.
The default verify query intentionally returns no papers, exercising RQ,
durable job state, and failure-alert delivery without downloading a corpus.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


def _json_request(url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    body = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"} if body is not None else {},
        method="POST" if body is not None else "GET",
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        result = json.load(response)
    if not isinstance(result, dict):
        raise ValueError(f"expected a JSON object from {url}")
    return result


def _wait_for_api(base_url: str, deadline: float) -> None:
    while time.monotonic() < deadline:
        try:
            health = _json_request(f"{base_url}/health")
            if health.get("status") in {"ok", "degraded"}:
                return
        except (OSError, urllib.error.URLError, ValueError):
            pass
        time.sleep(1)
    raise RuntimeError(f"API did not become ready before timeout: {base_url}")


def verify(args: argparse.Namespace) -> None:
    deadline = time.monotonic() + args.timeout
    _wait_for_api(args.base_url, deadline)
    created = _json_request(
        f"{args.base_url}/ingest/source",
        {"source": "arxiv", "query": args.query, "max_results": args.max_results},
    )
    job_id = created["job_id"]
    terminal: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        terminal = _json_request(f"{args.base_url}/jobs/{job_id}")
        if terminal["status"] in {"completed", "failed", "interrupted"}:
            break
        time.sleep(1)
    if terminal is None or terminal["status"] != args.expect_status:
        raise RuntimeError(
            f"job {job_id} expected {args.expect_status!r}; last state was {terminal!r}"
        )

    if args.alert_file:
        alert_path = Path(args.alert_file)
        while time.monotonic() < deadline:
            if alert_path.exists():
                alerts = [
                    json.loads(line)
                    for line in alert_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                if any(alert.get("job_id") == job_id for alert in alerts):
                    break
            time.sleep(0.5)
        else:
            raise RuntimeError(f"no webhook alert received for job {job_id}")

    print(json.dumps({"job_id": job_id, "job": terminal}, indent=2, sort_keys=True))


def receive(args: argparse.Namespace) -> None:
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length))
                with output.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(payload, sort_keys=True) + "\n")
                self.send_response(204)
                self.end_headers()
            except Exception:
                self.send_error(400)

        def log_message(self, format: str, *values: object) -> None:
            return

    ThreadingHTTPServer(("0.0.0.0", args.port), Handler).serve_forever()


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser()
    commands = root.add_subparsers(dest="command", required=True)

    verify_parser = commands.add_parser("verify")
    verify_parser.add_argument("--base-url", default="http://localhost:8000")
    verify_parser.add_argument(
        "--query",
        default="id:__sciquery_operational_smoke_no_result__",
    )
    verify_parser.add_argument("--max-results", type=int, default=1)
    verify_parser.add_argument("--expect-status", choices=["completed", "failed"], default="failed")
    verify_parser.add_argument("--alert-file", default="data/smoke/alerts.jsonl")
    verify_parser.add_argument("--timeout", type=float, default=180)
    verify_parser.set_defaults(func=verify)

    receiver_parser = commands.add_parser("receive")
    receiver_parser.add_argument("--port", type=int, default=8081)
    receiver_parser.add_argument("--output", required=True)
    receiver_parser.set_defaults(func=receive)
    return root


if __name__ == "__main__":
    options = parser().parse_args()
    options.func(options)
