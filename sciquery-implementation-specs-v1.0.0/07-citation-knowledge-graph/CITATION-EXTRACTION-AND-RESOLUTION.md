# Citation extraction and reference resolution

## Separation of concerns

Citation processing is split into five independently measurable steps:

1. bibliography entry detection;
2. field parsing;
3. in-text marker detection;
4. marker-to-bibliography linkage and context extraction;
5. bibliography-to-corpus entity resolution.

A single aggregate F1 obscures which step failed. SciQuery records and evaluates each layer.

## Resolution cascade

### R1 Exact identifier

Extract normalized arXiv IDs from structured fields and raw reference text. Resolve base ID exactly. If a referenced version is explicit and present, store it; otherwise point the edge to the paper and leave cited version unknown. DOI may be exact where the corpus paper carries the same normalized DOI.

### R2 High-confidence title/author/year

For references without exact identifiers:

1. retrieve title candidates using normalized exact/trigram and sparse search;
2. require strong title similarity;
3. require compatible year with configurable tolerance;
4. require author overlap unless title is exceptionally distinctive;
5. reject candidates with contradictory identifiers;
6. retain top candidates and features in evidence.

No neural/LLM decision is accepted without deterministic evidence and confidence calibration.

### R3 Ambiguous/unresolved

When top candidates are too close or below threshold, mark `AMBIGUOUS`/`UNRESOLVED`. Do not create an active citation edge. Re-resolution can occur after corpus growth or resolver revision.

## Initial confidence tiers

| Tier | Example evidence | Graph eligibility |
|---|---|---|
| VERIFIED | exact normalized arXiv ID/DOI and consistent metadata | yes |
| HIGH | near-exact title + author overlap + compatible year, calibrated precision target | yes, configurable |
| MEDIUM | title match with incomplete metadata | inspection/search feature only, no default traversal |
| LOW | weak candidate or LLM suggestion | no edge |

Thresholds are calibrated on the gold set to prioritize precision because false edges can mislead multi-hop retrieval.

## Citation context

For each marker, store exact marker text, sentence, paragraph, section heading, page, and offsets. Multiple markers in one sentence create separate marker records and may share context text. Context-to-query relevance is a retrieval feature; context-to-cited-abstract similarity is an analysis metric, not proof that the citation is correct.

## Citation intent

Automatic intent classification (`background`, `method`, `comparison`, `extension`, `critique`, `result_support`, `other`) is optional/deferred unless enough labeled data exists. V1 may use transparent lexical/section heuristics as diagnostics; it must not present unvalidated intent labels as fact.
