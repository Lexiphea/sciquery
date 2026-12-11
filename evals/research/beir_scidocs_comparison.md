| name | benchmark | ap_at_k | ap_at_k_delta_vs_bm25 | hit_rate_at_k | hit_rate_at_k_delta_vs_bm25 | mean_latency_sec | mean_latency_sec_delta_vs_bm25 | mrr | mrr_delta_vs_bm25 | ndcg_at_k | ndcg_at_k_delta_vs_bm25 | num_queries | precision_at_k | precision_at_k_delta_vs_bm25 | recall_at_k | recall_at_k_delta_vs_bm25 | retrieval_mode |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline_bm25 | scidocs | 0.0876 | 0.0000 | 0.4750 | 0.0000 | 0.0019 | 0.0000 | 0.2686 | 0.0000 | 0.1504 | 0.0000 | 1000.0000 | 0.0769 | 0.0000 | 0.1558 | 0.0000 | baseline_bm25 |
| ablation_no_reranker | scidocs | 0.1043 | 0.0167 | 0.5380 | 0.0630 | 0.0290 | 0.0271 | 0.3152 | 0.0466 | 0.1766 | 0.0262 | 1000.0000 | 0.0896 | 0.0127 | 0.1817 | 0.0260 | ablation_no_reranker |
| hybrid | scidocs | 0.0977 | 0.0101 | 0.5230 | 0.0480 | 2.0675 | 2.0656 | 0.2960 | 0.0274 | 0.1680 | 0.0176 | 1000.0000 | 0.0865 | 0.0096 | 0.1756 | 0.0198 | hybrid |
