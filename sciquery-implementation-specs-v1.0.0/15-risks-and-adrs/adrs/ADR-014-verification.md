# Synthesis verification fails closed

**Status:** Accepted  
**Date:** 2026-07-14

## Context

Academic trust requires evidence fidelity more than always returning fluent text.

## Decision

Provider output is schema/source/claim verified; unsupported claims are removed/downgraded or response fails.

## Alternatives considered

Return raw answer with disclaimer; LLM self-critique only.

## Consequences

Higher failure/partial rate and latency; honest behavior and measurable safety.

## Verification

The decision is verified by the related requirement, contract, tests, phase-gate evidence, and risk register. A material reversal requires a superseding ADR rather than editing history.
