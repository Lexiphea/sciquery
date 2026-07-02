# Synthesis evaluation

## Dimensions

1. **Schema validity:** parse and schema pass rate.
2. **Citation validity:** every referenced source/span exists.
3. **Claim support:** direct, indirect, conflicting, unsupported.
4. **Citation completeness:** proportion of material claims with adequate support.
5. **Source coverage:** useful retrieved sources represented or intentionally excluded.
6. **Answer relevance:** addresses the question without unsupported scope expansion.
7. **Faithfulness under conflict:** preserves disagreements/uncertainty.
8. **Abstention:** refuses or limits answer when evidence is insufficient.
9. **Latency/cost/usage:** provider time, retries, evidence/output tokens, subscription availability caveat.
10. **Robustness:** prompt injection, malformed evidence, duplicate/contradictory sources.

## Query set

At least 30 final audit queries across overview, comparison, lineage, focused evidence, insufficient evidence, and contradictory evidence. Use a mix of benchmark-derived and manually curated in-domain questions. Do not use provider-generated questions as the only evaluation source.

## Automatic checks

- JSON/schema pass;
- source/span referential integrity;
- claim citation presence;
- exact quote checks;
- named paper/entity/numeric consistency heuristics;
- local NLI support/contradiction diagnostic;
- unknown/fabricated bibliography detection;
- overlap and repetition;
- evidence coverage and truncation.

## Human expert audit

Two raters minimum, three preferred. All claims receive one rating; ≥20% receive overlapping ratings. Raters see the question, claim, cited spans, and limited context, but not system variant during blind comparison. Compute agreement suitable for nominal labels (Fleiss' kappa when three raters; Cohen's kappa for two on overlap) and report confidence interval where practical.

The proposed >0.75 agreement is a target, not a condition that invalidates results. Low agreement triggers guideline refinement and adjudication.

## Unsupported-claim definition

A material claim is unsupported when no cited evidence span entails or reasonably substantiates it, or when it asserts a stronger scope, causality, comparison, number, or certainty than the evidence. Hallucination/unsupported rate is unsupported material claims divided by all material claims, reported per synthesis and aggregate with bootstrap confidence interval.

Target <5%; release ceiling 10% for high-confidence published claims. Responses labeled partial/failed are reported separately and not excluded to improve metrics.

## Variants

- search evidence without graph versus graph-enabled evidence;
- provider raw output versus SciQuery verified output;
- direct evidence chunks versus abstract-only;
- prompt versions only on development set;
- optional provider/model comparison if access permits.
