# Chunking specification

## Objectives

Chunks must be useful for evidence retrieval and citation verification while preserving scholarly structure and exact source location. Chunking is versioned and reproducible.

## Primary profiles

### Paper representation

Concatenate normalized title, primary categories, and abstract with field tags. Use for paper-level dense retrieval. The title is not numerically “weighted” by multiplying vectors; prominence is achieved through placement, field tags, separate title/abstract embeddings where evaluated, or learned model behavior.

### Evidence chunks

- section-aware;
- target 384 model tokens;
- hard maximum 512;
- overlap 64 only within the same section;
- sentence-aligned boundaries;
- preserve citation markers as normalized placeholders linked to marker IDs;
- headings prepended as metadata, not duplicated into the source span;
- references section excluded from ordinary evidence retrieval but retained for citation tasks;
- tables/equations represented with placeholders and nearby captions, with quality flags.

### Citation-context chunks

Sentence containing the marker plus configurable previous/next sentence or full paragraph. Store the exact sentence and paragraph separately. These chunks support reference resolution diagnostics and citation-aware ranking.

## Deterministic algorithm

1. Traverse sections in source order.
2. Segment paragraphs into sentences with a locked library/revision.
3. Add complete sentences until target/hard max.
4. If one sentence exceeds hard max, split by token window and mark `oversize_sentence_split`.
5. Emit span with page and character offsets.
6. Start the next chunk from the configured overlap boundary without crossing sections.
7. Validate monotonic offsets, non-empty text, and reconstructable coverage.

## Evaluation variables

Compare at least one shorter and one longer profile on a pilot set. Record retrieval quality, evidence precision, vector count, index size, embedding time, and synthesis token utilization. Select the primary profile before sealing the final snapshot.
