# Multi-hop citation-aware retrieval

## Objectives

Graph expansion should recover relevant lineage or follow-up papers missed by text retrieval without turning popularity into relevance or exceeding the search budget.

## Seed selection

Use top textual candidates after fusion/reranking. Default seed count is 5–10. A seed must meet minimum relevance and not be a duplicate version. Seeds expose rank and score to graph features.

## Expansion policies

### One-hop citation policy

Collect both cited and citing neighbors with high-confidence active edges. Direction is a feature:

- outgoing citations often indicate foundations/related prior work;
- incoming citations may indicate follow-up, replication, or application.

This is not an intent guarantee.

### Two-hop deep policy

Allowed only in `deep`. Expand the best one-hop candidates, not every neighbor. Deduplicate paths, prevent cycles, and cap total nodes. Path length receives a penalty; a two-hop candidate normally requires independent textual relevance.

### Shared-neighbor policy

A candidate referenced by multiple high-ranked seeds can receive a capped support boost. Raw citation degree is normalized/capped to prevent canonical/popular papers from overwhelming niche relevance.

## Reference scoring policy

A graph candidate records:

- maximum/aggregate seed relevance;
- best path length;
- direction sequence;
- minimum/mean edge confidence;
- number of independent seed paths, capped;
- citation-context query relevance where available;
- independent dense/sparse/reranker score;
- degree-normalized features.

An initial rule-based blend is preferred over a trained learning-to-rank model because training labels are limited. Every coefficient is configuration and ablated.

## Budgets

| Mode | depth | seeds | per-seed fan-out | total nodes | graph wall time |
|---|---:|---:|---:|---:|---:|
| fast | 1 | 5 | 10 | 40 | 100 ms |
| balanced | 1 | 10 | 25 | 150 | 250 ms |
| deep | 2 | 15 | 30 then 10 | 500 | 1,000 ms |

Values are initial caps and tightened if hardware requires. Database query timeout is lower than API timeout.

## Ablation fairness

Compare graph-on and graph-off using identical dense/sparse candidates, reranker, final result limit, and total candidate budget where possible. Report graph-only discoveries, displaced relevant documents, latency, and category/degree biases.
