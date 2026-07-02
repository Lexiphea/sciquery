# Retrieval pseudocode

```python
async def search(request, deadline):
    snapshot = resolve_snapshot(request.snapshot_id)
    config = resolve_mode_config(request.mode)
    query = normalize_query(request.query)

    dense_task = dense_retriever.search(
        query=query,
        snapshot=snapshot,
        filters=request.filters,
        k=config.dense_k,
        deadline=deadline.child(config.dense_budget_ms),
    )
    sparse_task = sparse_retriever.search(
        query=query,
        snapshot=snapshot,
        filters=request.filters,
        k=config.sparse_k,
        deadline=deadline.child(config.sparse_budget_ms),
    )
    dense, sparse = await gather_with_degradation(dense_task, sparse_task)
    candidates = to_paper_candidates(dense, sparse)
    candidates = reciprocal_rank_fusion(candidates, k=config.rrf_k)
    candidates = deterministic_filter_and_deduplicate(candidates)

    if config.rerank and deadline.remaining_ms > config.rerank_min_start_ms:
        candidates = await reranker.rerank(
            query, candidates[:config.rerank_k], deadline=deadline
        ) + candidates[config.rerank_k:]

    if config.graph and deadline.remaining_ms > config.graph_min_start_ms:
        graph_candidates = await graph.expand(
            seeds=candidates[:config.graph_seed_k],
            query=query,
            depth=config.graph_depth,
            node_budget=config.graph_node_budget,
            per_seed_limit=config.graph_per_seed_limit,
            min_confidence=config.graph_min_confidence,
            deadline=deadline,
        )
        candidates = graph_blend(candidates, graph_candidates, config.graph_policy)

    results = select_results(candidates, limit=request.limit)
    explanations = build_explanations_from_recorded_features(results)
    return persist_and_respond(results, explanations, stage_timings, diagnostics)
```

## Required invariants

- `gather_with_degradation` requires at least one valid candidate source.
- `to_paper_candidates` prevents chunk-count bias.
- fusion receives ranks, not uncalibrated raw score arithmetic.
- graph expansion cannot exceed time/node/fan-out/depth bounds.
- explanations derive from features and paths actually used.
- response identifies skipped/failed stages.
