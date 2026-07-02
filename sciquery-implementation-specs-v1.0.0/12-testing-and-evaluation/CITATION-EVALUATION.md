# Citation extraction and graph evaluation

## Gold-set design

Minimum viable gold: 30 stratified papers. Target: 100 as proposed. Stratify across arXiv categories, years, paper lengths, reference styles, TeX/PDF characteristics, and parser quality. Include common and difficult documents; do not select only famous well-formatted papers.

## Annotation layers

1. bibliography entry boundaries/count;
2. fields: title, authors, year, venue, DOI/arXiv identifier;
3. in-text marker spans;
4. marker-to-bibliography linkage;
5. citation context sentence/paragraph;
6. target paper identity when present in corpus;
7. final citation edge correctness.

Annotation guidelines define normalization, partial fields, multiple works in one entry, repeated markers, author-year versus numeric styles, and ambiguous targets. Double-annotate at least a subset and adjudicate disagreements.

## Metrics

- reference detection precision/recall/F1 by exact/overlap boundary;
- field exact/normalized match and token-level F1;
- marker detection/linkage F1;
- identifier extraction precision/recall;
- resolution top-1 precision/recall/F1 and ambiguity/coverage;
- final active edge precision/recall/F1;
- context sentence/paragraph linkage accuracy;
- metrics stratified by parser profile/category/year/reference style/confidence tier.

## Acceptance interpretation

The proposal's 85%+ F1 target must be attached to a named task. The release target is ≥85% final edge or identifier-resolution F1 on the declared gold set, while reference detection/field results are separately reported. If achieved only for common formats or high-confidence tier, report coverage and strata rather than an unqualified number.

## Error taxonomy

`BIBLIOGRAPHY_MISSED`, `REFERENCE_SPLIT`, `REFERENCE_MERGED`, `TITLE_CORRUPT`, `AUTHOR_CORRUPT`, `YEAR_ERROR`, `IDENTIFIER_MISSED`, `IDENTIFIER_WRONG`, `MARKER_MISSED`, `MARKER_WRONG_REFERENCE`, `CONTEXT_BOUNDARY`, `TARGET_NOT_IN_CORPUS`, `RESOLUTION_FALSE_POSITIVE`, `RESOLUTION_FALSE_NEGATIVE`, `AMBIGUOUS`, `PARSER_NO_STRUCTURE`.

## Graph retrieval ablation

A graph contribution experiment uses only edges above the declared confidence threshold. Repeat the retrieval evaluation with all citation edges, exact-only edges, and graph-off to quantify quality/coverage trade-offs and sensitivity to extraction error.
