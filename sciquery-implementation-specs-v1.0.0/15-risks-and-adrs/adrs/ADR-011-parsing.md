# GROBID primary with PyMuPDF fallback

**Status:** Accepted  
**Date:** 2026-07-14

## Context

No single parser handles heterogeneous PDFs perfectly; proposal names both classes of tools.

## Decision

Use GROBID TEI for scholarly structure/references and PyMuPDF for validation/page text fallback.

## Alternatives considered

PyMuPDF only; custom ML parser; Science Parse primary.

## Consequences

Operational service plus fallback/quality policy; partial papers are explicitly labeled.

## Verification

The decision is verified by the related requirement, contract, tests, phase-gate evidence, and risk register. A material reversal requires a superseding ADR rather than editing history.
