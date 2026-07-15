# Product vision and scope

## Product statement

SciQuery converts a bounded, reproducible corpus of arXiv computer-science papers into a searchable semantic citation network. It helps a researcher discover conceptually relevant work, follow explicit scholarly lineage, inspect the evidence behind ranking, and request a multi-paper synthesis whose claims are linked to source spans.

## Research question translated into product behavior

The proposal asks whether a domain-specific RAG architecture can improve the efficiency, comprehensiveness, and discoverability of literature synthesis. The product therefore must produce measurable artifacts for three comparisons:

1. lexical versus domain-aware semantic retrieval;
2. flat retrieval versus citation-aware graph expansion;
3. ranked sources alone versus constrained, attributed synthesis.

The product is not considered successful merely because it generates fluent text. It must expose the retrieved evidence, record the exact retrieval configuration, and support repeatable ablation experiments.

## In-scope capabilities

- Discover arXiv metadata for selected CS/ML/AI categories and date ranges.
- Track immutable arXiv versions and maintain canonical paper identity.
- Acquire PDFs for private research processing under a throttled policy.
- Parse structured text, sections, references, in-text citation markers, and page coordinates when available.
- Normalize titles, authors, categories, dates, identifiers, and versions.
- Chunk scholarly text with section and offset provenance.
- Generate locally hosted scientific embeddings and store model/revision metadata.
- Build HNSW indexes and sparse indexes.
- Execute fast, balanced, and deep search modes.
- Rerank candidate papers with a local cross-encoder.
- Resolve references to corpus papers and preserve unresolved references.
- Construct and traverse citation and semantic-similarity relations.
- Assemble evidence packages and generate cited synthesis through a provider-neutral interface.
- Use a local Pi/ACP adapter authenticated interactively through the user's ChatGPT/Codex entitlement.
- Run retrieval, extraction, synthesis, ablation, latency, throughput, and resource evaluations.
- Expose REST APIs and a minimal browser interface for search, source inspection, synthesis, ingestion status, and evaluation reports.

## Explicitly out of scope for first release

- Non-English processing and multilingual retrieval.
- Domains outside selected arXiv CS categories except external benchmark diagnostics.
- Publisher or paywalled crawling.
- Public redistribution or serving of arXiv PDFs without explicit license permission.
- Knowledge-graph completion, inductive link prediction, GNN recommendation, or probabilistic discovery of unstated citations.
- Full production identity management, organizations, billing, or multi-tenancy.
- An unattended public LLM service backed by personal ChatGPT subscription credentials.
- Advanced collaborative review workflows, annotations, saved projects, or systematic-review protocol management.
- Real-time force-directed graph visualization.
- Fine-tuning large language models.
- Training a new embedding model from scratch. Model adaptation is optional and evidence-gated.

## Primary user

A computer-science researcher or student who needs to scope a topic, discover related papers using different terminology, trace citations, compare findings, and produce a source-grounded starting point for a literature review. SciQuery assists discovery and synthesis; it does not replace reading or scholarly judgment.

## Product principles

1. **Search remains useful without generation.**
2. **Every derived result is reproducible.**
3. **Every generated claim must be inspectable.**
4. **Canonical data precedes projections.**
5. **Automation respects source limits and rights.**
6. **Small-corpus correctness precedes scale claims.**
7. **Negative and inconclusive experimental results remain valid outcomes.**
8. **Optional infrastructure must not become a single point of truth.**
