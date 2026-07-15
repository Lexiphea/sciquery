# PostgreSQL is canonical; OpenSearch and Neo4j are projections

**Status:** Accepted  
**Date:** 2026-07-14

## Context

The proposal needs vector, lexical, and graph capabilities, but making three stores co-authoritative creates divergence risk.

## Decision

Store authoritative metadata, text, workflows, vectors, references, and edges in PostgreSQL. Rebuild OpenSearch/Neo4j from outbox/canonical rows.

## Alternatives considered

Neo4j canonical graph, OpenSearch canonical documents, PostgreSQL-only.

## Consequences

Optional stores can fail/degrade and be rebuilt; projection lag must be visible.

## Verification

The decision is verified by the related requirement, contract, tests, phase-gate evidence, and risk register. A material reversal requires a superseding ADR rather than editing history.
