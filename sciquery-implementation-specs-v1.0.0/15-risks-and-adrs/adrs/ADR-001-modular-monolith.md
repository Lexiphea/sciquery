# Modular monolith with process-separated workers

**Status:** Accepted  
**Date:** 2026-07-14

## Context

A single developer needs low operational overhead, shared transactions, and fast refactoring while PDF/model work must not block web requests.

## Decision

Use one Python codebase divided into bounded contexts and application ports; deploy API and specialized workers separately.

## Alternatives considered

Microservices-first, one synchronous process, workflow platform.

## Consequences

Clear domain boundaries and horizontal workers without distributed transaction complexity; later extraction remains possible.

## Verification

The decision is verified by the related requirement, contract, tests, phase-gate evidence, and risk register. A material reversal requires a superseding ADR rather than editing history.
