# Synthesis via the `pi` CLI

SciQuery's default synthesis providers are `anthropic`, `openai`,
`openai_compatible`, and `mock`. This runbook covers the optional `pi` provider:
a direct, isolated subprocess call to the locally installed
[`pi`](https://pi) CLI. It replaces the spec's Pi/ACP Node gateway with a
simpler adapter (single trusted local operator).

The `pi` provider uses the operator's local ChatGPT/Codex subscription through
pi's `openai-codex` provider. **No API key or subscription credential is stored
in SciQuery** (`.env`, database, logs). Auth lives only in pi's local cache
(`~/.pi/agent/`).

## Enabling it

```
SCIQUERY_LLM_PROVIDER=pi
SCIQUERY_PI_PATH=pi                # or an absolute path, e.g. /opt/homebrew/bin/pi
SCIQUERY_PI_PROVIDER=openai-codex  # pi provider name
SCIQUERY_PI_MODEL=gpt-5.6-luna     # any id from `pi --list-models`
SCIQUERY_PI_THINKING_LEVEL=high    # pi reasoning level
SCIQUERY_PI_TIMEOUT_SECONDS=120
```

The default provider is unchanged; set `SCIQUERY_LLM_PROVIDER=pi` explicitly.

## Isolation (defense in depth)

Every `pi` invocation is built by `PiSynthesisProvider.build_argv` with a fixed
set of isolation flags, asserted by tests:

```
pi -p --mode json --no-tools --no-extensions --no-skills \
   --no-context-files --no-session \
   --provider <provider> --model <model> \
   --thinking <thinking-level> \
   --system-prompt <system> <prompt>
```

- `--no-tools` / `--no-extensions` / `--no-skills` — the coding-agent harness
  cannot read, write, edit, or run anything, even if the untrusted evidence
  tries to induce it (SEC-003).
- `--no-context-files` — no `AGENTS.md` / `CLAUDE.md` discovery.
- `--no-session` — ephemeral; nothing persisted.
- The subprocess runs in a fresh empty temp directory (nothing to expose).

The prompt injection defense has two halves: these agent-isolation flags, and
the injection-hardened system prompt (evidence is declared untrusted data inside
a delimited `<SCIQUERY_EVIDENCE>` block, and embedded instructions are ignored).

## Checking auth

```
pi --list-models          # lists openai-codex models when authenticated
pi -p --no-session "hi"   # a trivial round-trip
```

If pi is not authenticated, run `pi`, then `/login`, choose OpenAI
ChatGPT/Codex, and complete browser auth. Reauth is a manual operator step; the
system does not automate it.

## Fail-closed behavior

`PiSynthesisProvider` fails closed (raises `ComponentUnavailable`, surfaced as a
503 problem response) when:

- `pi` is not installed / not on `PATH` (`FileNotFoundError`);
- `pi` exits non-zero (unauthenticated, quota, provider error);
- the call exceeds `SCIQUERY_PI_TIMEOUT_SECONDS` (the child is killed);
- `pi` returns no assistant text.

Independently, if the model returns malformed or schema-invalid JSON, the
synthesizer retries once with the validation error appended, then fails closed
with `verification_status = "failed"` (no unverified answer is published).

## NLI claim verification (V4)

Per-claim support (CLAIM-VERIFICATION.md V4) is scored by a local NLI
cross-encoder rather than lexical overlap. Each claim (hypothesis) is scored
against its cited evidence spans (premises) with a
`sentence_transformers.CrossEncoder` NLI model; the highest entailment
probability across a claim's cited spans decides its status:

- `>= SCIQUERY_SYNTHESIS_NLI_ENTAILMENT_THRESHOLD` (default `0.6`) -> `direct`;
- within `[partial_threshold, entailment_threshold)` -> `cited_unverified`;
- `< SCIQUERY_SYNTHESIS_NLI_PARTIAL_THRESHOLD` (default `0.3`) -> `unsupported`
  (contradicted or insufficiently supported).

Max-over-spans mirrors the lexical OR-semantics (one span may fully support a
claim) and keeps an unrelated low-entailment span from masking a well-supported
one. Referential integrity (V2) still runs first: unknown/missing citation ids
are `unsupported` before any scorer executes. The tri-state document status and
its thresholds are unchanged; only the per-claim support scorer was upgraded.

Configuration:

```
SCIQUERY_SYNTHESIS_NLI_ENABLED=true                                   # default
SCIQUERY_SYNTHESIS_NLI_MODEL=cross-encoder/nli-deberta-v3-xsmall      # default
SCIQUERY_SYNTHESIS_NLI_ENTAILMENT_THRESHOLD=0.6
SCIQUERY_SYNTHESIS_NLI_PARTIAL_THRESHOLD=0.3
```

The model is loaded lazily as a singleton on first use, so **the first synthesis
call that reaches the NLI path pays the one-time model load**; later calls reuse
it. Verification never crashes synthesis: if the model cannot load or a scoring
call raises, that claim degrades to the conservative lexical scorer and the
downgrade is flagged on the result (`retrieval_debug.verification_degraded =
true`, with `verification_mode = "nli"`). Setting
`SCIQUERY_SYNTHESIS_NLI_ENABLED=false` uses the lexical path directly. Tests
inject a fake scorer and never download a model.

## Smoke tests

With `pi` installed and authenticated:

```
SCIQUERY_LLM_PROVIDER=pi uv run python -c "from sciquery.synthesis import get_provider; \
print(get_provider().complete('Reply with exactly: pong', 'ping', 64, 0.0))"
```

This is the smallest auth/provider check: it performs one isolated live `pi`
call and prints the assistant text.

For the full application path, run:

```
# Deterministic and offline; suitable for local/CI regression checks.
uv run python scripts/smoke_synthesis_e2e.py --provider mock

# Live subscription-auth path; no API key is read or stored.
uv run python scripts/smoke_synthesis_e2e.py --provider pi
```

The full smoke command creates a disposable PDF and temporary workspace, then
exercises `/v1/ingest/upload`, immediate indexing, `/v1/retrieve`, and
`/v1/synthesize`. It fails unless the answer has structured citations and both
provenance records are durable:

- `search_run_id` identifies the retrieval run that selected the evidence;
- `evidence_package_id` identifies the immutable source/span package;
- the evidence-package row is linked to that search run before the provider
  call, so even a failed Pi call leaves an auditable input package.

The temporary PDF, database, and indexes are deleted when the command exits.
Do not run the live Pi variant in CI; CI uses the mock variant and never
requires a local login.

## API response provenance

Both synchronous `POST /v1/synthesize` responses and completed asynchronous
`POST /v1/synthesize/jobs` results include `search_run_id` and
`evidence_package_id`. Existing SQLite databases receive the nullable
`evidence_packages.search_run_id` column automatically during application
startup.
