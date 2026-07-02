# Claim and citation verification

## Verification layers

### V1 Schema validity

The response must parse as JSON and validate against the versioned synthesis schema. Deterministic syntax cleanup may remove code fences or trailing whitespace. Semantic reconstruction of missing claims/citations is prohibited.

### V2 Referential integrity

Every `source_id` and `span_id` must exist in the evidence package; a span must belong to the stated source; claim IDs must be unique; citation arrays must be non-empty for material claims.

### V3 Quote/offset integrity

When a response includes quoted text or offsets, normalize safe whitespace and verify it occurs in the referenced span. Long copied passages are rejected/truncated according to quotation policy.

### V4 Lexical/semantic support

Use a layered, conservative verifier:

1. check key entities/numbers/negation against cited spans;
2. run local NLI/entailment model as a diagnostic score;
3. identify contradiction or insufficient support;
4. aggregate across cited spans without allowing an unrelated span to mask a contradiction;
5. apply calibrated thresholds from a held-out annotated set.

NLI is not treated as infallible. High-risk claims involving quantitative results, comparisons, causation, or “first/best” require direct textual support and stricter checks.

### V5 Coverage and citation placement

Every material sentence/claim has support; citations are attached to the relevant claim, not merely listed globally. Sources named in the answer must be in evidence.

## Policy outcomes

- direct/indirect supported claims remain;
- conflicting claims remain only with explicit uncertainty and both sides cited;
- unsupported claims are removed from the published answer or cause failure if removal breaks coherence;
- excessive unsupported ratio causes `FAILED`;
- low evidence coverage produces a limitations statement;
- verifier errors fail closed for verified publication.

## Manual audit protocol

Sample final syntheses across query types and source counts. Raters view each atomic claim and cited span, label `direct`, `indirect`, `conflicting`, or `unsupported`, and record citation correctness. At least 20% overlap supports inter-rater reliability. Three raters are ideal; two are the minimum practical design. Institutional guidance determines whether formal ethics review is needed.
