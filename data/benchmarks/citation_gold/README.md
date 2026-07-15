# Citation Extraction Gold Set

This directory holds the manually verified citation-extraction benchmark used by
`sciquery.evaluation.citation_quality.load_citation_gold`.

Annotate 100 papers. Each paper entry should identify the source PDF with
`paper_id`, `pdf_path`, or both, and include a `references` list. A gold
reference is the human-verified bibliographic record for one reference as it
should be extracted from the paper, not merely the raw reference string.

Each reference object must include these keys:

- `author`: first author or canonical author string; use `null` only when no
  author can be verified.
- `title`: canonical cited work title.
- `venue`: journal, conference, archive, or publisher venue; use `null` when
  genuinely absent.
- `year`: publication year as an integer, or `null` when unknown.
- `doi`: DOI without a URL prefix when known, or `null` when no DOI can be
  verified.

The loader accepts either a top-level list of paper objects or an object with a
`papers` list. See `example.json` for the preferred shape.
