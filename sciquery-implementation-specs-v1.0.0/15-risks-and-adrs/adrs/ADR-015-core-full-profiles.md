# Core and full infrastructure profiles

**Status:** Accepted  
**Date:** 2026-07-14

## Context

Running every service in every loop is costly for one developer, but evaluation still needs the technology comparisons.

## Decision

Core uses PostgreSQL FTS/edges; full adds OpenSearch/Neo4j for proposal baselines and graph experiments.

## Alternatives considered

Full stack always; PostgreSQL only.

## Consequences

Lower development burden with faithful full-profile evaluation.

## Verification

The decision is verified by the related requirement, contract, tests, phase-gate evidence, and risk register. A material reversal requires a superseding ADR rather than editing history.
