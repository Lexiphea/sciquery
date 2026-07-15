# Immutable research artifacts

**Status:** Accepted  
**Date:** 2026-07-14

## Context

Research results must be reproducible despite continuously changing source metadata and models.

## Decision

Seal corpus snapshots and use immutable model/index/evidence/evaluation generations with active pointers.

## Alternatives considered

Always query current mutable corpus/index.

## Consequences

More storage/metadata, but comparisons and audit become defensible.

## Verification

The decision is verified by the related requirement, contract, tests, phase-gate evidence, and risk register. A material reversal requires a superseding ADR rather than editing history.
