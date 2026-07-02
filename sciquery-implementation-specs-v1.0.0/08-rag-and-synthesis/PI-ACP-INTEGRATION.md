# Pi Agent ACP integration specification

## Selected profile

The capstone uses Pi as the LLM integration layer and `pi-acp` as an ACP bridge to Pi's RPC mode. The user authenticates Pi interactively with the OpenAI ChatGPT/Codex subscription via Pi's `/login` provider flow. This design is limited to one trusted local operator.

## Why a separate gateway

The main application is Python. ACP and Pi are Node-oriented process integrations. A small Node gateway isolates:

- process lifecycle and ACP JSON-RPC;
- subscription-authenticated Pi configuration;
- streaming/event translation;
- permission denial;
- concurrency and timeout enforcement;
- provider volatility from the Python domain/application layer.

The gateway is not a general coding-agent API.

## Process topology

```text
FastAPI/worker --private HTTP + bearer token--> agent-gateway
agent-gateway --ACP JSON-RPC over stdio--> pi-acp
pi-acp --Pi RPC--> pi
pi --interactive local auth cache--> OpenAI/Codex entitlement
```

Pi and `pi-acp` are installed/configured on the trusted host. Their auth/session directories are not mounted into the API/worker containers. The gateway may run natively on the host or in a tightly controlled local container with only required auth mounts.

## Setup sequence

1. Install a locked Node 22+ runtime.
2. Install Pi using the currently documented package name and create a lock/compatibility manifest.
3. Run `pi`, execute `/login`, choose OpenAI ChatGPT/Codex, and complete browser authentication.
4. Confirm a simple interactive prompt.
5. Install/pin `pi-acp`; run its compatibility smoke test against the installed Pi revision.
6. Configure the SciQuery agent gateway with `PI_ACP_COMMAND`, an empty/sandbox working directory, a strong gateway token, allowed origin/service address, timeout, and max concurrency.
7. Start gateway bound to `127.0.0.1` or a private container network.
8. Run `scripts/agent_smoke_test.py` with fake mode, then live mode.

## ACP lifecycle

The gateway acts as an ACP client:

1. spawn `pi-acp` with stdin/stdout pipes;
2. send `initialize` with protocol/client capabilities;
3. create a session with an absolute sandbox `cwd` and no MCP servers;
4. send `session/prompt` with a single text prompt containing the synthesis instruction/evidence envelope;
5. consume session updates, collecting only bounded assistant text and safe status/tool metadata;
6. respond to permission requests by selecting a reject/deny option; no approval is delegated to documents or the model;
7. stop on protocol stop reason, timeout, output limit, cancellation, or child exit;
8. close/kill child and redact diagnostics.

Because ACP and `pi-acp` evolve, all message shapes are isolated in `AcpTransport`, version-negotiated, and checked by golden contract fixtures. A compatibility upgrade requires CI tests plus a live local smoke test.

## Tool policy

Synthesis requires text generation only. Pi's coding tools (`read`, `write`, `edit`, `bash`) are not necessary. The gateway:

- uses an empty non-repository working directory;
- does not expose source PDFs or application code through the cwd;
- supplies no MCP servers;
- advertises no delegated filesystem/terminal capabilities;
- denies permission requests;
- treats tool invocation attempts as a security/quality event;
- can terminate a session after repeated tool attempts.

This is defense in depth; prompts alone are not a security boundary.

## Authentication and safety boundary

Personal ChatGPT/Pi credentials remain local. They are never copied into SciQuery `.env`, database, logs, ZIP artifacts, or browser. The gateway is private, token-authenticated, rate-limited, and disabled by default. A future public/automated deployment must use an approved programmatic authentication method, not a personal subscription session.

## Gateway API

`GET /health` returns process readiness and provider/auth indication without account identity or tokens.  
`POST /v1/generate` accepts a bounded provider request and returns raw text, stop reason, timings, protocol version, and redacted diagnostics. Only the Python synthesis service can call it.

## Timeouts and concurrency

Default maximum concurrent live Pi sessions is one. Queue additional synthesis jobs. Child startup, initialize, prompt, idle-stream, and total deadlines are separate. On timeout, send cancellation if supported, then terminate gracefully, then force kill after a short grace period.

## Known risks

- `pi-acp` describes itself as MVP-style and may introduce minor breaking changes.
- Subscription limits and availability are outside SciQuery's control.
- A coding-agent harness may attempt tools despite a synthesis-only prompt.
- Authentication caches are sensitive local files.
- Output behavior can change with provider/model revisions.

Mitigations are pinning, isolation, fake-provider CI, golden ACP tests, live pre-demo checks, bounded retries, and an alternate provider port.
