# Benchmark-selected local non-LLM models

**Status:** Accepted  
**Date:** 2026-07-14

## Context

User permits local hosting; proposal requires domain-specific embeddings but evidence should drive model choice.

## Decision

Use local embedding/reranker/verifier adapters and choose exact revisions through G1 evaluation.

## Alternatives considered

Hosted embedding APIs; hard-code SPECTER2 without benchmark.

## Consequences

Requires model registry and selection experiment; avoids vendor lock and unsupported quality assumptions.

## Verification

The decision is verified by the related requirement, contract, tests, phase-gate evidence, and risk register. A material reversal requires a superseding ADR rather than editing history.
