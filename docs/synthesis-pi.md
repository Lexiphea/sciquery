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
SCIQUERY_PI_MODEL=gpt-5.6-sol      # any id from `pi --list-models`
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

## One-command smoke test

With `pi` installed and authenticated:

```
SCIQUERY_LLM_PROVIDER=pi uv run python -c "from sciquery.synthesis import get_provider; \
print(get_provider().complete('Reply with exactly: pong', 'ping', 64, 0.0))"
```

This performs a single live `pi` call and prints the assistant text. Do not run
it in CI — CI uses fakes and never requires a live login.
