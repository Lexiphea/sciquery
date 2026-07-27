| name | benchmark | ap_at_k | ap_at_k_delta_vs_bm25 | hit_rate_at_k | hit_rate_at_k_delta_vs_bm25 | mean_latency_sec | mean_latency_sec_delta_vs_bm25 | mrr | mrr_delta_vs_bm25 | ndcg_at_k | ndcg_at_k_delta_vs_bm25 | num_queries | precision_at_k | precision_at_k_delta_vs_bm25 | recall_at_k | recall_at_k_delta_vs_bm25 | retrieval_mode |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline_bm25 | scidocs | 0.0758 | 0.0000 | 0.3860 | 0.0000 | 0.0051 | 0.0000 | 0.2571 | 0.0000 | 0.1257 | 0.0000 | 1000.0000 | 0.1088 | 0.0000 | 0.1101 | 0.0000 | baseline_bm25 |
| semantic_only | scidocs | 0.0726 | -0.0032 | 0.3880 | 0.0020 | 0.0064 | 0.0013 | 0.2502 | -0.0069 | 0.1224 | -0.0033 | 1000.0000 | 0.1074 | -0.0014 | 0.1092 | -0.0010 | semantic_only |
| ablation_no_reranker | scidocs | 0.0857 | 0.0099 | 0.4240 | 0.0380 | 0.0137 | 0.0086 | 0.2896 | 0.0325 | 0.1406 | 0.0149 | 1000.0000 | 0.1204 | 0.0116 | 0.1224 | 0.0123 | ablation_no_reranker |
| hybrid | scidocs | 0.0854 | 0.0096 | 0.4200 | 0.0340 | 0.0606 | 0.0555 | 0.2848 | 0.0277 | 0.1405 | 0.0147 | 1000.0000 | 0.1210 | 0.0122 | 0.1229 | 0.0128 | hybrid |
