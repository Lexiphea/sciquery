# RRF fusion with bounded graph boost

**Status:** Accepted  
**Date:** 2026-07-14

## Context

Raw scores are not calibrated and graph popularity must not replace topical relevance.

## Decision

Fuse sparse/dense ranks using RRF, rerank a bounded set, and apply graph features as a capped later-stage contribution.

## Alternatives considered

Weighted raw score sum; graph-first traversal; learned ranker now.

## Consequences

Transparent, robust baseline; coefficients/limits remain experimental configuration.

## Verification

The decision is verified by the related requirement, contract, tests, phase-gate evidence, and risk register. A material reversal requires a superseding ADR rather than editing history.
