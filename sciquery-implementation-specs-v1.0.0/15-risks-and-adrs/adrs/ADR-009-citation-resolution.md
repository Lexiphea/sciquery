# Conservative exact-first citation resolution

**Status:** Accepted  
**Date:** 2026-07-14

## Context

False edges can propagate through graph retrieval; precision is more important than coverage for traversal.

## Decision

Resolve exact arXiv/DOI first, then calibrated title/author/year heuristics; ambiguous references produce no active edge.

## Alternatives considered

LLM-only resolution; always choose top candidate.

## Consequences

Graph may be sparse but trustworthy; unresolved coverage is reported.

## Verification

The decision is verified by the related requirement, contract, tests, phase-gate evidence, and risk register. A material reversal requires a superseding ADR rather than editing history.
