# One-second target is search-only

**Status:** Accepted  
**Date:** 2026-07-14

## Context

LLM generation is variable and not compatible with a defensible one-second end-to-end cited synthesis target in this architecture.

## Decision

Apply <1s p95 target to warm `fast` search; synthesis has separate async/streaming target.

## Alternatives considered

Keep literal one-second synthesis; remove latency target.

## Consequences

Search can be optimized/measured; synthesis remains useful without distorting claims.

## Verification

The decision is verified by the related requirement, contract, tests, phase-gate evidence, and risk register. A material reversal requires a superseding ADR rather than editing history.
