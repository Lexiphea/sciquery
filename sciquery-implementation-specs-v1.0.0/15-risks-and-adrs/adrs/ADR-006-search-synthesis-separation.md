# Separate search and synthesis resources

**Status:** Accepted  
**Date:** 2026-07-14

## Context

Search must remain available when provider/auth/quota fails and needs independent latency evaluation.

## Decision

`POST /v1/search` is synchronous/non-generative; synthesis freezes evidence and runs asynchronously.

## Alternatives considered

Single combined RAG endpoint.

## Consequences

Two contracts/UI states; greatly improved reliability and experimental clarity.

## Verification

The decision is verified by the related requirement, contract, tests, phase-gate evidence, and risk register. A material reversal requires a superseding ADR rather than editing history.
