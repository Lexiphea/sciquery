| name | benchmark | ap_at_k | ap_at_k_delta_vs_bm25 | hit_rate_at_k | hit_rate_at_k_delta_vs_bm25 | mean_latency_sec | mean_latency_sec_delta_vs_bm25 | mrr | mrr_delta_vs_bm25 | ndcg_at_k | ndcg_at_k_delta_vs_bm25 | num_queries | precision_at_k | precision_at_k_delta_vs_bm25 | recall_at_k | recall_at_k_delta_vs_bm25 | retrieval_mode |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline_bm25 | scifact | 0.6210 | 0.0000 | 0.8000 | 0.0000 | 0.0041 | 0.0000 | 0.6337 | 0.0000 | 0.6644 | 0.0000 | 300.0000 | 0.0867 | 0.0000 | 0.7816 | 0.0000 | baseline_bm25 |
| ablation_no_reranker | scifact | 0.5447 | -0.0763 | 0.7633 | -0.0367 | 0.0566 | 0.0525 | 0.5535 | -0.0802 | 0.5979 | -0.0664 | 300.0000 | 0.0840 | -0.0027 | 0.7468 | -0.0348 | ablation_no_reranker |
| hybrid | scifact | 0.6440 | 0.0230 | 0.8267 | 0.0267 | 2.9235 | 2.9195 | 0.6578 | 0.0241 | 0.6891 | 0.0247 | 300.0000 | 0.0910 | 0.0043 | 0.8116 | 0.0299 | hybrid |
