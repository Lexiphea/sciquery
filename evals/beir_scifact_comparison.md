| name | benchmark | ap_at_k | ap_at_k_delta_vs_bm25 | hit_rate_at_k | hit_rate_at_k_delta_vs_bm25 | mean_latency_sec | mean_latency_sec_delta_vs_bm25 | mrr | mrr_delta_vs_bm25 | ndcg_at_k | ndcg_at_k_delta_vs_bm25 | num_queries | precision_at_k | precision_at_k_delta_vs_bm25 | recall_at_k | recall_at_k_delta_vs_bm25 | retrieval_mode |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline_bm25 | scifact | 0.6099 | 0.0000 | 0.7400 | 0.0000 | 0.0052 | 0.0000 | 0.6248 | 0.0000 | 0.6418 | 0.0000 | 300.0000 | 0.1553 | 0.0000 | 0.7193 | 0.0000 | baseline_bm25 |
| semantic_only | scifact | 0.4147 | -0.1952 | 0.5833 | -0.1567 | 0.0063 | 0.0010 | 0.4231 | -0.2017 | 0.4563 | -0.1855 | 300.0000 | 0.1280 | -0.0273 | 0.5708 | -0.1485 | semantic_only |
| ablation_no_reranker | scifact | 0.5243 | -0.0857 | 0.7000 | -0.0400 | 0.0138 | 0.0085 | 0.5376 | -0.0873 | 0.5661 | -0.0757 | 300.0000 | 0.1500 | -0.0053 | 0.6752 | -0.0441 | ablation_no_reranker |
| hybrid | scifact | 0.6345 | 0.0246 | 0.7767 | 0.0367 | 0.0654 | 0.0601 | 0.6510 | 0.0262 | 0.6701 | 0.0283 | 300.0000 | 0.1673 | 0.0120 | 0.7568 | 0.0376 | hybrid |
