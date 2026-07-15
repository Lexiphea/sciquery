# Specification conventions

## Requirement IDs

- `BR-*`: business/research requirement
- `FR-*`: functional requirement
- `NFR-*`: non-functional requirement
- `DR-*`: data requirement
- `SEC-*`: security/privacy/licensing requirement
- `OPS-*`: operational requirement
- `EVAL-*`: evaluation requirement

## Status labels

- **Required:** mandatory for capstone release.
- **Conditional:** mandatory only when the associated profile or feature flag is enabled.
- **Target:** desired threshold to be measured, not assumed.
- **Hypothesis:** research claim requiring evidence.
- **Deferred:** explicitly outside the first release.

## Acceptance-test format

Each release-blocking requirement is mapped to one or more test or evidence identifiers. Automated tests use `AT-*`; benchmark/evaluation evidence uses `EV-*`; operational exercises use `OE-*`.

## Data classifications

- `PUBLIC_METADATA`: arXiv descriptive metadata and application-generated public identifiers.
- `RESEARCH_CONTENT`: PDFs and extracted content used privately for research processing.
- `DERIVED_MODEL_DATA`: embeddings, indexes, similarity edges, and evaluation artifacts.
- `SECRET`: credentials, tokens, encryption keys, internal auth secrets.
- `OPERATIONAL`: logs, metrics, job details, and traces.
