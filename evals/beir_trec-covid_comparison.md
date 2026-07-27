| name | benchmark | ap_at_k | ap_at_k_delta_vs_bm25 | hit_rate_at_k | hit_rate_at_k_delta_vs_bm25 | mean_latency_sec | mean_latency_sec_delta_vs_bm25 | mrr | mrr_delta_vs_bm25 | ndcg_at_k | ndcg_at_k_delta_vs_bm25 | num_queries | precision_at_k | precision_at_k_delta_vs_bm25 | recall_at_k | recall_at_k_delta_vs_bm25 | retrieval_mode |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline_bm25 | trec-covid | 0.5432 | 0.0000 | 1.0000 | 0.0000 | 0.0033 | 0.0000 | 0.7939 | 0.0000 | 0.5669 | 0.0000 | 50.0000 | 0.6400 | 0.0000 | 0.0161 | 0.0000 | baseline_bm25 |
| semantic_only | trec-covid | 0.2236 | -0.3195 | 0.7800 | -0.2200 | 0.0047 | 0.0014 | 0.5628 | -0.2311 | 0.2865 | -0.2803 | 50.0000 | 0.3080 | -0.3320 | 0.0071 | -0.0090 | semantic_only |
| ablation_no_reranker | trec-covid | 0.2798 | -0.2633 | 0.8000 | -0.2000 | 0.0112 | 0.0079 | 0.6270 | -0.1669 | 0.3358 | -0.2311 | 50.0000 | 0.3540 | -0.2860 | 0.0085 | -0.0076 | ablation_no_reranker |
| hybrid | trec-covid | 0.6784 | 0.1352 | 1.0000 | 0.0000 | 0.0751 | 0.0718 | 0.8890 | 0.0951 | 0.6795 | 0.1127 | 50.0000 | 0.7540 | 0.1140 | 0.0187 | 0.0026 | hybrid |
