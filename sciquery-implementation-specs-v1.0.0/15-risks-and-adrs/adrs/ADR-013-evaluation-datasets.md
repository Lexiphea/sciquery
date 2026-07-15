# Primary and diagnostic datasets

**Status:** Accepted  
**Date:** 2026-07-14

## Context

TREC-COVID appears in proposal but is out of target domain. In-domain data is needed while keeping an established benchmark.

## Decision

Use SciFact and in-domain arXiv citation-context data as primary; retain TREC-COVID as secondary diagnostic.

## Alternatives considered

Drop TREC-COVID; make it a release gate; use synthetic LLM queries only.

## Consequences

Balanced external and domain evidence; citation labels remain noisy and require audits.

## Verification

The decision is verified by the related requirement, contract, tests, phase-gate evidence, and risk register. A material reversal requires a superseding ADR rather than editing history.
