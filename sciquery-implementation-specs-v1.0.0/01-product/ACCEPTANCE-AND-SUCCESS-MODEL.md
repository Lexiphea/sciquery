# Acceptance and success model

## Release acceptance versus research success

A software release can be accepted even when a research hypothesis is not supported. Release acceptance concerns correctness, reproducibility, safety, operability, and completion of the declared evaluation. Research success concerns measured improvements. The final report must preserve this distinction.

## Mandatory release gates

| Gate | Pass condition |
|---|---|
| RG-01 Reproducible corpus | snapshot manifest can be rematerialized from source metadata; every member has an inclusion/exclusion status |
| RG-02 End-to-end ingestion | fixture and pilot sets complete with idempotent retry and visible failure taxonomy |
| RG-03 Search correctness | API contract tests pass; result provenance and deduplication are correct |
| RG-04 Citation integrity | unresolved references are preserved; resolved edges carry evidence/confidence; no silent ambiguous match promotion |
| RG-05 Synthesis safety | output schema, evidence freezing, citation ID validation, and fail-closed verification pass |
| RG-06 Evaluation reproducibility | primary benchmark matrix completes with manifests, per-query metrics, confidence intervals, and ablations |
| RG-07 Operations | backup/restore exercise and projection rebuild exercise complete |
| RG-08 Source compliance | arXiv throttle and non-redistribution controls pass; UI links to source |
| RG-09 Agent isolation | personal credentials absent from artifacts; gateway private and permission-restricted |
| RG-10 Documentation | requirement, design, test, risk, and decision traceability has no unexplained mandatory gaps |

## Performance gates

The under-one-second objective is tested only for `POST /v1/search` using `mode=fast`, warm services and models, a declared snapshot no larger than the largest successfully profiled corpus, and a fixed concurrency profile. Network time between the test driver and local deployment is included; LLM synthesis is excluded.

A failed performance target does not invalidate all research. The release may be labeled **functionally complete, target not achieved** when correctness gates pass and the bottleneck is measured and discussed.

## Search quality decision rule

For each primary dataset, report mean metric, 95% bootstrap confidence interval, per-query delta distribution, and an effect size. Graph or reranking is declared beneficial only when its benefit is not explained solely by retrieving more candidates or increasing latency beyond the compared budget.

## Synthesis publication policy

A synthesis may be returned as:

- `verified`: all material claims have valid evidence links and pass configured support checks;
- `partial`: verified claims are returned, with unsupported/uncertain claims removed and limitations stated;
- `failed`: evidence is insufficient, provider output is invalid, or verifier confidence is below policy.

The UI must not display `partial` as equivalent to `verified`.
