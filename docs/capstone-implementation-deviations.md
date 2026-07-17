# Capstone Implementation Deviations

This document records deliberate implementation differences between the proposal in
`docs/Capstone Project-1.pdf` and the current SciQuery system. It does not imply
supervisor approval. Any item that affects assessment should be reviewed with the
supervisor and either accepted or replaced with the originally proposed approach.

## Citation extraction approach

### Proposal

The methodology permits established extraction tools such as GROBID, Science Parse, or
PyMuPDF. The project timeline separately includes a "fine-tune extraction model"
milestone.

### Implementation

SciQuery uses a PyMuPDF-based parser with deterministic reference, citation-marker, and
citation-context extraction. Reference resolution uses DOI, arXiv identifier, and
title/author/year matching. The parser and resolver are covered by automated tests and
can be evaluated against the proposal's 100-paper gold set.

### Rationale

Fine-tuning an extraction model is not necessary to answer the research question if an
established parser reaches the required citation-extraction quality. The proposal's
expected outcome is an extraction pipeline with at least 0.85 F1, not ownership of a
newly trained extraction model.

### Acceptance condition

Retain the current approach if measured citation-extraction F1 reaches the target.
Otherwise integrate a stronger parser or fine-tuned extraction model and repeat the
evaluation.

## Corpus size

### Proposal

The project timeline includes collecting 5,000 papers. The scope and expected outcomes
instead describe a corpus of numerous computer-science papers with capacity to scale,
without making 5,000 papers an explicit acceptance threshold.

### Implementation

SciQuery prioritizes a connected citation corpus over a large but disconnected corpus.
Reference-following expansion adds papers that are cited by existing corpus members,
then re-resolves references and rebuilds the citation graph.

### Rationale

Multi-hop citation retrieval requires connected papers. Adding arbitrary papers can
increase the corpus count without producing usable citation paths. A smaller connected
corpus is more useful for functional validation, while HNSW memory profiling can test
larger index sizes independently.

### Acceptance condition

Record both the final paper count and connectivity statistics. Expand to 5,000 real
papers if the supervisor treats the timeline milestone as mandatory; otherwise retain
the connected-corpus approach and report the smaller corpus as a limitation.

## Keyword baselines

### Proposal

The methodology names TF-IDF and BM25 implemented in Elasticsearch.

### Implementation

SciQuery uses in-process TF-IDF and BM25 indexes.

### Rationale

The ranking families and comparison objective are preserved without introducing a
distributed Elasticsearch service into a single-node capstone deployment.

### Acceptance condition

Use identical corpus, query, and relevance judgments across all retrieval modes. Report
the implementation difference with the baseline results.

## Knowledge graph storage

### Proposal

The methodology calls for a graph database containing citation and semantic-similarity
relationships.

### Implementation

SciQuery uses a persisted NetworkX `MultiDiGraph` plus relational `graph_edges` records.

### Rationale

The implementation supports typed citation and semantic edges, multi-hop traversal,
co-citation queries, persistence, and reproducible local deployment without requiring a
separate graph-database service.

### Acceptance condition

Demonstrate the required graph queries and multi-hop traversal over real citation edges.
Adopt a dedicated graph database only if corpus scale or query performance exceeds the
current implementation's limits.
