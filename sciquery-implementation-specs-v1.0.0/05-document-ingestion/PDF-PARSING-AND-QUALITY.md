# PDF parsing and quality specification

## Input validation

- HTTPS source host allowlist includes official arXiv download hosts only.
- Redirect chain length is bounded and every host revalidated.
- Maximum PDF byte size defaults to 100 MB; lower values may be used after profiling.
- Content signature and parser detection must agree with PDF.
- Maximum pages defaults to 500 for automated processing.
- Encrypted/password-protected PDFs are quarantined.
- Parse subprocess/service uses request, CPU, memory, and output-size limits.

## GROBID extraction contract

Required fields when available:

- document title, abstract, authors, affiliations, identifiers;
- ordered body divisions and headings;
- paragraphs, notes, captions, formulas as text placeholders;
- bibliography entries with structured fields;
- in-text citation markers linked to bibliography IDs;
- page/coordinate data when produced by the profile.

The raw TEI is retained. Internal normalization does not discard fields it does not yet use; extra TEI fragments can be referenced in parser metadata.

## PyMuPDF role

PyMuPDF is not treated as equivalent to a scholarly parser. It validates page count, can extract page text and block coordinates, detects empty/image-only pages, and supplies a fallback body text. OCR is outside the default scope; image-only papers are quarantined or explicitly marked unsupported.

## Quality scorecard

| Signal | Example threshold/action |
|---|---|
| non-whitespace text | reject if below 500 characters unless known short paper |
| title consistency | flag if normalized source/parsed similarity is low |
| page coverage | flag pages with no extracted text; reject pervasive emptiness |
| section structure | informational; absence may permit partial profile |
| bibliography count | compare parser refs and marker targets; zero may be legitimate but flagged |
| marker linkage | percentage of markers linked to reference entries |
| reference field completeness | title/author/year/identifier coverage distribution |
| Unicode/control characters | normalize safe whitespace; preserve math symbols; reject binary contamination |
| duplicate text | detect repeated headers/footers and pathological page duplication |

Readiness uses explicit rules, not a single opaque score. Evaluation stratifies by parse profile and quality flags.

## Parser nondeterminism

Re-running the same parser revision/profile on the same PDF should produce stable normalized output. If hashes differ, retain both raw outputs, compare normalized semantic content, and flag the run. Final corpus processing should use one locked container/model revision.
