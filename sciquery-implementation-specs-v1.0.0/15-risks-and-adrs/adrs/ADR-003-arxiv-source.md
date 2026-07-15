# arXiv-only initial source

**Status:** Accepted  
**Date:** 2026-07-14

## Context

User narrowed initial source to arXiv; depth and compliance matter more than shallow multi-source adapters.

## Decision

Implement one source adapter with OAI-PMH/API metadata, private PDF processing, source links, and strict global throttle.

## Alternatives considered

OpenAlex/Semantic Scholar/Crossref/multiple sources now.

## Consequences

Simpler identity/version model; external citation coverage is limited and unresolved references remain.

## Verification

The decision is verified by the related requirement, contract, tests, phase-gate evidence, and risk register. A material reversal requires a superseding ADR rather than editing history.
