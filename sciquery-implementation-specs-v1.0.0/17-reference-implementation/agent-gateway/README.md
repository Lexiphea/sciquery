# SciQuery Pi/ACP agent gateway

This local Node process isolates SciQuery from the fast-moving Pi/ACP integration. Its private HTTP contract is stable; its ACP adapter is replaceable and covered by recorded-message tests in the full implementation.

## Security classification

The ChatGPT/Codex subscription path is a **trusted, single-user, local demonstration profile**. It must not be exposed to the public internet, shared among untrusted users, embedded into a SaaS product, or used from unattended CI. The gateway binds to loopback by default, requires a bearer token, rejects oversized bodies, permits one active live request by default, spawns Pi with an empty temporary working directory, supplies no MCP servers, and denies agent permission requests.

## Prerequisites for live mode

1. Install Node.js 22 or later.
2. Install Pi using its current documented package.
3. Run Pi's interactive `/login` flow and choose the ChatGPT/Codex subscription provider offered by Pi.
4. Install/configure `pi-acp`; it bridges ACP JSON-RPC over stdio to Pi RPC.
5. Pin the exact Pi and `pi-acp` versions in `compatibility.json` after the smoke test.

Do not store subscription tokens in this repository. Pi owns its local credential store. SciQuery only calls the local adapter process.

## Fake mode

```bash
npm install
cp .env.example .env
npm run dev
curl -sS http://127.0.0.1:8787/health/ready
```

The default `AGENT_FAKE=true` path is deterministic and does not spawn an agent.

## Live mode

```bash
export AGENT_GATEWAY_TOKEN="$(openssl rand -hex 32)"
export AGENT_FAKE=false
export PI_ACP_COMMAND=pi-acp
export PI_ACP_ARGS_JSON='[]'
export AGENT_WORK_ROOT="$PWD/.agent-work"
npm run dev
```

Run `../scripts/pi_acp_smoke.py --token "$AGENT_GATEWAY_TOKEN"` from another terminal. Review all process output locally. Do not expose port 8787 beyond loopback.

## Private HTTP API

`POST /v1/generate`:

```json
{
  "request_id": "uuid-or-stable-id",
  "system_prompt": "bounded instructions",
  "user_prompt": "evidence package and requested output contract",
  "timeout_ms": 120000
}
```

Response:

```json
{
  "request_id": "...",
  "provider": "pi-acp",
  "model": null,
  "text": "raw model text",
  "usage": null,
  "duration_ms": 1234,
  "protocol_events": 9
}
```

SciQuery's Python service remains responsible for JSON-schema validation, source-reference validation, claim normalization, evidence support checks, and publication policy. Raw model output is never treated as verified.

## Compatibility warning

ACP and `pi-acp` may evolve. The live transport here is a reference adapter, not a substitute for pinning and testing the exact deployed versions. Before a final evaluation, capture initialize/session/update/permission/cancel transcripts from the pinned versions, update the decoder and fixtures, and seal `compatibility.json` into the evaluation manifest.
