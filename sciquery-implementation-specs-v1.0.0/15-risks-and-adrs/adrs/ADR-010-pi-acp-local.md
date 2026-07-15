# Pi/ACP subscription adapter is trusted-local only

**Status:** Accepted  
**Date:** 2026-07-14

## Context

User selected existing Pi/ACP and subscription. Personal subscription auth is appropriate for local work, not public unattended service.

## Decision

Use a private Node ACP gateway to `pi-acp`/Pi with interactive ChatGPT/Codex login, no public exposure/tools, and provider abstraction.

## Alternatives considered

Direct OpenAI API only; embed Pi SDK in Python; public gateway.

## Consequences

Adds volatile adapter and local setup; mitigated by isolation/golden tests/fake provider.

## Verification

The decision is verified by the related requirement, contract, tests, phase-gate evidence, and risk register. A material reversal requires a superseding ADR rather than editing history.
