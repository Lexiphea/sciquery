# Metadata normalization

## Title normalization for identity matching

The resolver creates a normalized title by Unicode NFKC, lowercase, whitespace collapse, punctuation-to-space except meaningful symbols, LaTeX command simplification, and removal of a conservative set of article-like prefixes only for a secondary comparison key. Original title remains authoritative for display.

## Author normalization

Source order and original display name are retained. A comparison key lowercases, normalizes Unicode, removes punctuation, and handles `family, given` versus `given family`. Initials are not expanded. Name matching alone is never enough for a high-confidence reference resolution.

## Dates

Store source timestamps in UTC. Preserve both submitted and updated dates. Publication year for display is derived and labeled; it is not confused with a parsed reference year.

## Categories

Store every source category and exactly one primary category when provided. A version may change categories; category filters operate on the matched/active version. Category display names are configuration data, not hardcoded domain logic.

## Abstract and text

Collapse source line wrapping while retaining Unicode and math text. HTML/XML is parsed, not stripped with regular expressions. A text hash is calculated after canonical normalization; raw source remains available for audit.

## Duplicate detection

Exact arXiv ID/version controls identity. PDF hash duplicates across different IDs are recorded as `duplicate_content_candidate` but not automatically merged. Similar titles/abstracts create an operator-review signal, never an identity merge.
