# SciQuery: AI-Powered Synthesis Engine for Academic Research

**Capstone Project 2 — Documentation**

Lam Shai Yhong (22081129)
Bachelor of Science (Honours) in Computer Science
Supervisor: Dr Javid Iqbal Thirapattur
School of Computing and Artificial Intelligence, Faculty of Engineering and Technology
Sunway University

---

## Abstract

The exponential growth of academic literature has created a critical bottleneck for researchers who must manually synthesize vast and fragmented bodies of work. Traditional keyword-based search tools miss semantically related papers and ignore the citation relationships that encode research lineages, while newer synthesis platforms lack deep citation-lineage mapping. This project presents **SciQuery**, a retrieval-augmented generation (RAG) system purpose-built for scholarly synthesis. The implemented system unites dense vector search over domain-specific SPECTER embeddings, BM25 sparse retrieval, reciprocal rank fusion, cross-encoder re-ranking, a citation-aware knowledge graph, and a constrained language model that produces attributed multi-document summaries with per-claim citation enforcement and verification. The system was evaluated on the BEIR benchmark (SciFact, SciDocs, TREC-COVID) against BM25, dense-only, and fusion-without-re-ranking baselines, and deployed end-to-end over a 228-paper computer-science corpus with a web interface for reading, corpus-wide question answering, and interactive graph exploration. Hybrid retrieval improved nDCG@10 over the BM25 baseline on TREC-COVID (0.567 → 0.680) and SciFact (0.664 → 0.689) while maintaining sub-second warm retrieval latency (58–110 ms in the benchmark harness; ~340–640 ms end-to-end in the live application at the default re-ranking depth). Results on SciDocs were neutral-to-negative, and the citation-graph channel's contribution could not be isolated within the BEIR protocol, which builds no citation graph. A user evaluation with 40 participants further demonstrated end-to-end workability (94.6% task completion across the six core workflows; overall rating 7.2/10), surfacing response latency and answer verification as the main friction points. The work demonstrates that a purpose-built, fully attributable RAG architecture for academic literature is practical on commodity hardware, while honestly documenting the evaluation gaps that remain.

---

# Chapter 1: Introduction

## 1.1 Introduction

Researchers attempting to understand the state of knowledge in their field face a body of literature that grows faster than any individual can read. The volume of published research doubles approximately every 9–15 years depending on the field (Bornmann & Mutz, 2015), and estimates for the time required to complete a PhD-level literature review range from several months to over a year (Borah et al., 2017; Tenopir et al., 2019). The tools most researchers rely on — keyword search engines over paper metadata — were not designed for synthesis: they return lists of documents, not integrated understanding, and they treat each paper as an independent object rather than a node in a web of citations.

SciQuery addresses this problem with a Retrieval-Augmented Generation (RAG) system specifically optimized for academic research papers. The system combines semantic search powered by domain-specific embeddings, a structured knowledge graph of citations and semantic relationships, and a generative component capable of synthesizing information across multiple papers with enforced, verifiable source attribution. Unlike general-purpose RAG systems, SciQuery is designed with academic-specific features: citation extraction and resolution that links papers by their explicit bibliographic references, multi-channel hybrid retrieval that fuses semantic, lexical, and graph evidence, evidence packages that freeze exactly what the language model saw before it generated a single word, and network visualization that lets researchers navigate the citation landscape visually.

This document reports on the completed implementation and evaluation of SciQuery. Chapter 1 restates the research framing. Chapter 2 reviews the literature that informed the design. Chapter 3 describes the research and development methodology and the system as actually built. Chapter 4 presents and discusses the empirical results.

## 1.2 Background Study

The traditional approach to academic literature synthesis relies on keyword-based search and manual review. This method is fundamentally limited by the expressiveness of Boolean queries and the inability of exact matching to capture semantic relationships (Manning et al., 2008). A researcher searching for "deep learning interpretability" will receive documents matching those exact keywords but may miss highly relevant papers discussing "explainable AI" or "neural network transparency" — the same concepts under different terminology.

Existing platforms each cover only part of the problem. Google Scholar offers broad coverage but purely lexical retrieval with no synthesis capability and no semantic understanding of queries. Semantic Scholar maintains a literature graph and paper embeddings, but its citation graph is not integrated into search ranking and its AI-generated summaries (TLDRs) are single-paper, not cross-paper synthesis. Consensus AI generates claim-based synthesis with citations, but does not use the citation graph for discovery and is optimized for life-sciences claim verification rather than exploratory computer-science research (Gusenbauer & Haddaway, 2020). None of these systems combines semantic retrieval, citation-graph awareness, and constrained multi-paper synthesis in a single pipeline.

Two research developments make such a combination feasible. First, the RAG framework (Lewis et al., 2020) demonstrated that grounding a generative language model in retrieved documents substantially improves factuality on knowledge-intensive tasks, and that the external knowledge base can be updated without retraining — essential for a domain where new papers appear daily. Second, domain-specific document embeddings trained on scientific text with citation-informed objectives (such as SPECTER) substantially outperform general-purpose embeddings on scientific retrieval tasks (Singh et al., 2023). Combined with efficient approximate nearest-neighbor indexing (Malkov & Yashunin, 2020), these advances allow sub-second semantic retrieval over large paper corpora on commodity hardware.

The citation network itself is an underexploited retrieval signal. When paper A cites paper B, that is an explicit acknowledgment of conceptual or methodological dependency; the citation network encodes research lineages that are lost when papers are treated as independent documents. Graph-based RAG surveys (Peng et al., 2024) show that structural traversal enables multi-hop reasoning and improved retrieval accuracy beyond flat document similarity. SciQuery operationalizes this insight by extracting citations directly from PDFs, resolving them against the corpus, and using the resulting graph as a third retrieval channel alongside dense and sparse text search.

## 1.3 Research Question

**How can a Retrieval-Augmented Generation (RAG) system specifically optimized for academic research papers enhance the efficiency, comprehensiveness, and discoverability of literature synthesis by leveraging semantic embeddings, citation-aware knowledge graphs, and multi-paper synthesis capabilities?**

This inquiry is grounded in recent work demonstrating that RAG frameworks significantly improve the factuality and relevance of generative AI systems (Lewis et al., 2020; Gao et al., 2024), and that embeddings trained specifically on scientific corpora achieve substantially better semantic understanding of scientific literature than general-purpose models. The project integrates these technologies into a cohesive system that addresses the specific workflows and information needs of academic researchers.

## 1.4 Research Objectives

Three technical objectives guide the work:

1. **Comparative analysis.** To perform a comparative analysis of existing academic search and synthesis platforms — specifically Google Scholar, Semantic Scholar, and Consensus AI — to identify functional limitations in multi-hop reasoning, citation-context awareness, and automated literature synthesis.
2. **System architecture.** To architect a scalable, autonomous data ingestion and indexing pipeline for academic papers, utilizing domain-specific RAG with semantic search, vector indexing, and a citation-aware semantic linking system to construct an interconnected knowledge graph of the research domain.
3. **Evaluation.** To test the system using a comprehensive evaluation framework combining retrieval metrics (precision, recall, nDCG, MRR) and citation quality metrics, validating performance against baseline retrieval methods.

## 1.5 Scope and Limitations

### 1.5.1 Project Scope

The project is a focused technical investigation into the architecture and functional utility of a RAG-powered academic research synthesis engine. The delivered scope comprises:

- A semantic search pipeline using domain-specific embeddings (SPECTER) with HNSW approximate nearest-neighbor indexing.
- A citation extraction system combining PDF parsing, heuristic bibliographic reference parsing, and multi-stage identifier resolution (DOI, arXiv ID, fuzzy title matching).
- A data ingestion pipeline with source adapters for arXiv, Semantic Scholar, Crossref, OpenAlex, and local PDF upload, with metadata normalization, deduplication, versioning, and provenance capture.
- A knowledge graph with citation edges and semantic-similarity edges, supporting bounded traversal, co-citation queries, bridge-paper discovery, and citation-path tracing.
- A constrained synthesis component that produces attributed multi-document answers with per-claim citation enforcement and verification.
- A web interface (reading view with PDF viewer and grounded chat, corpus-wide ask view, and interactive graph explorer), which exceeded the proposal's API-only scope.
- An evaluation harness with BEIR benchmark integration and retrieval/citation/synthesis metric computation.

### 1.5.2 Explicit Limitations and Boundaries

- **Domain focus.** The corpus concentrates on English-language computer science, machine learning, and AI literature (228 arXiv papers at time of evaluation). Other domains and languages are excluded at this stage; the architecture is modular to support later expansion.
- **No advanced graph reasoning.** The system constructs explicit citation networks from stated bibliographic references; knowledge-graph completion and inductive link prediction remain out of scope. Accurate construction and retrieval from explicit relationships is prioritized over probabilistic inference.
- **Citation extraction is heuristic-bounded.** Extraction quality is constrained by the underlying parsing approach; atypical citation formats may not be correctly parsed or linked, resulting in missed graph edges. Resolution is deliberately precision-biased: only references resolved with confidence ≥ 0.7 become graph edges.
- **Evaluation boundaries.** System effectiveness is validated through benchmark evaluation, automated system validation, and a user evaluation with 40 participants (Section 4.6). The user evaluation was run as an anonymous, consent-gated questionnaire rather than under a formal institutional ethics process, and it relies on a modest convenience sample and self-reported measures, so its findings characterize this participant group rather than a defined research population. Several planned evaluations (citation-extraction accuracy against the gold set, the leakage-masked citation-derived query-pair benchmark with graph-channel ablation, synthesis fidelity scoring, concurrent load testing) were implemented as harnesses but not executed in the reported evaluation cycle (see Section 4.7).

## 1.6 Research Significance, Sustainability and Impact

**Significance.** SciQuery demonstrates that the three research threads identified in the literature — dense scientific-document retrieval, citation-graph construction, and constrained generative synthesis — can be integrated into one coherent, fully local, end-to-end system with complete provenance: every synthesized claim is traceable to a frozen evidence span with a content hash, and every retrieval run is persisted with per-stage timings and per-channel diagnostics. This level of attributability exceeds what current commercial platforms expose and directly addresses the trust deficit that limits adoption of AI tools in formal research workflows.

**Sustainability.** The system is designed to remain current and cheap to operate. The knowledge base updates continuously through scheduled ingestion and an arXiv digest review queue without retraining any model — the core sustainability advantage of the RAG paradigm (Lewis et al., 2020). All models used for retrieval (SPECTER, MiniLM cross-encoder, DeBERTa NLI) are small, open, and run locally on CPU, Apple MPS, or CUDA, avoiding recurring inference costs and vendor lock-in for the retrieval tier. Papers are stored content-addressed and deduplicated; indexes rebuild incrementally on upload. The software stack (Python/FastAPI, SQLite, hnswlib, TypeScript/Vite) has no mandatory cloud dependencies and runs on a single commodity machine.

**Impact.** By reducing literature discovery and triage time, transforming fragmented PDF collections into a navigable semantic-citation network, and grounding every generated claim in verifiable sources, SciQuery offers a pathway to accelerate scientific discovery and reduce redundant human effort. The precision-first citation graph and hallucination-controlled synthesis design also contribute a reusable pattern for trustworthy AI assistance in evidence-critical domains beyond academia.

---

# Chapter 2: Literature Review

## 2.1 List of Literature Reviews

The project is situated at the intersection of several rapidly advancing fields: information retrieval, semantic search, retrieval-augmented generation, citation analysis, and knowledge graph construction. The review progresses through the following themes: foundational transformer architecture, the RAG framework and its evaluation, semantic embeddings for scientific text, citation extraction and knowledge graphs, and vector database technologies.

| # | Article Title | Authors & Year | Key Findings | Relevance to Project |
|---|---|---|---|---|
| 1 | Retrieval-Augmented Generation for Large Language Models: A Survey | Gao et al. (2024) | Categorized RAG variants (Naive, Advanced, Modular) across 100+ papers; external knowledge bases significantly improve factuality and enable dynamic knowledge updates. | Comprehensive RAG survey informing SciQuery's modular architecture and re-ranking design. |
| 2 | A Comprehensive Survey of Retrieval-Augmented Generation: Evolution, Current Landscape and Future Directions | Gupta et al. (2024) | Documented performance improvements through retrieval enhancement; identified scalability, bias mitigation, and real-time inference as primary challenges. | Overview of the RAG landscape; highlights practical deployment challenges relevant to scaling the corpus. |
| 3 | Retrieval-Augmented Generation for AI-Generated Content: A Survey | Zhao et al. (2024) | RAG improves robustness and accuracy by retrieving relevant objects from data stores; effective for dynamic knowledge and reduced computational overhead. | Informs retriever–generator interaction design and augmentation strategy. |
| 4 | Evaluation of Retrieval-Augmented Generation: A Survey | Yu et al. (2024) | Identified retriever-focused, generator-focused, and system-wide evaluation phases; categorized metrics by retrieval quality, generation quality, and end-to-end performance. | Directly informs the evaluation framework: metric taxonomy for retrieval accuracy, generation quality, and citation fidelity. |
| 5 | Graph Retrieval-Augmented Generation: A Survey | Peng et al. (2024) | GraphRAG captures relational knowledge more effectively than flat document retrieval; structural traversal enables multi-hop reasoning and improved accuracy. | Validates the knowledge-graph retrieval channel; demonstrates citation graph structure enhances retrieval beyond semantic similarity alone. |
| 6 | SciRepEval: A Multi-Format Benchmark for Scientific Document Representations | Singh et al. (2023) | State-of-the-art models struggle to generalize across task formats; benchmarked SPECTER and SciNCL; multi-embedding approaches improve performance. | Validates the choice of domain-specific scientific embeddings (SPECTER) over general-purpose models. |
| 7 | LLMs are Also Effective Embedding Models: An In-depth Overview | Tao et al. (2024) | LLM-based embeddings achieve state-of-the-art performance through strategic training; contrastive learning and hard negative mining improve retrieval quality. | Informs embedding-generation strategy and documents advanced training techniques applicable to scientific embeddings. |
| 8 | A Comprehensive Survey on Automatic Knowledge Graph Construction | Zhong et al. (2023) | Machine learning methods achieve promising results in automated KG construction; entity extraction and relationship identification remain challenging for specialized domains. | Methodological foundation for citation extraction and relationship identification in academic papers. |
| 9 | LLMs for Knowledge Graph Construction and Reasoning: Recent Capabilities and Future Opportunities | Zhu et al. (2024) | LLMs demonstrate robust contextual learning for entity extraction; multi-agent approaches improve KG construction accuracy and enable complex reasoning. | Explores modern LLM-based approaches that could augment or replace traditional citation extraction tools. |
| 10 | S2ORC: The Semantic Scholar Open Research Corpus | Lo et al. (2020) | Created a corpus of 81.1M papers with 8.1M full texts and resolved citations, three times larger than previous corpora; demonstrated scalability of automated extraction and linking. | Validates feasibility of large-scale academic paper processing and multi-source metadata normalization. |
| 11 | Construction of the Literature Graph in Semantic Scholar | Ammar et al. (2018) | Constructed a literature graph with papers, authors, and entities as nodes using neural sequence models; enabled semantic queries across papers at scale. | Informs the knowledge-graph construction approach; demonstrates practical literature graphs with millions of relationships. |
| 12 | Dense Passage Retrieval for Open-Domain Question Answering | Karpukhin et al. (2020) | Dual-encoder dense retriever trained with contrastive learning outperformed strong keyword-based systems by 9–19% in top-20 passage retrieval accuracy. | Foundational retrieval architecture; establishes learned dense representations over keyword matching for semantic search. |
| 13 | Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks | Lewis et al. (2020) | RAG models combining dense retrieval with generation achieved higher factuality and specificity than parametric baselines; the document index can be replaced without retraining. | Seminal paper justifying the RAG architecture; validates external knowledge bases to ground LLMs and prevent hallucination. |
| 14 | Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs | Malkov & Yashunin (2020) | HNSW achieves superior recall–latency tradeoffs versus other ANN methods; sub-millisecond retrieval with high accuracy on large-scale datasets. | Core indexing technology for the vector database; enables SciQuery to scale while keeping retrieval fast. |
| 15 | Attention Is All You Need | Vaswani et al. (2017) | The Transformer architecture with multi-head self-attention achieved state-of-the-art results while training significantly faster than recurrent models. | Foundational to modern NLP: all domain-specific embeddings and LLMs used in SciQuery are built on the Transformer architecture. |
| 16 | Accelerating Approximate Nearest Neighbor Search in Hierarchical Graphs with Shortcuts | Gong et al. (2025) | Learned shortcuts eliminate redundant level navigations in HNSW, improving search efficiency while maintaining accuracy. | Documents recent advances in vector-search optimization; suggests future performance improvements for large-scale paper retrieval. |

## 2.2 Findings of Literature Review

### 2.2.1 The Problem: Information Overload in Academic Literature

The traditional approach to academic literature synthesis relies on keyword-based search and manual review, fundamentally limited by the expressiveness of Boolean queries and the inability of exact-match algorithms to capture semantic relationships. A search for "deep learning interpretability" misses highly relevant papers on "explainable AI" or "neural network transparency". Furthermore, existing systems fail to leverage the citation graph — the explicit acknowledgment of which papers influenced which findings. The citation network encodes deep information about research lineages, conceptual dependencies, and methodological evolution that is lost when papers are treated as independent documents. SciQuery addresses these limitations through a purpose-built RAG system combining semantic understanding with citation-aware retrieval.

### 2.2.2 Semantic Search as the Foundation

The RAG framework (Lewis et al., 2020) combines a retriever with a generative component that synthesizes information from retrieved documents. Unlike purely parametric language models that encode knowledge implicitly in weights, RAG systems maintain an explicit knowledge base updatable without retraining — critical for academic research where new papers are published continuously. For the retriever, domain-specific embeddings trained on academic literature (Singh et al., 2023) generate dense vector representations in which semantically similar documents occupy nearby regions of vector space, so a query about "neural network pruning" retrieves papers about "model compression" and "weight quantization" even when those exact terms do not appear. Dense retrieval alone, however, is not uniformly superior: Karpukhin et al. (2020) established dense retrieval as a viable alternative to sparse methods, while subsequent evaluation surveys (Yu et al., 2024) emphasize that hybrid combinations and re-ranking stages consistently outperform any single retrieval channel — a finding directly confirmed by this project's own benchmark results (Chapter 4). Embeddings are indexed using approximate nearest-neighbor structures; HNSW (Malkov & Yashunin, 2020) provides the recall–latency tradeoff that keeps retrieval sub-second at corpus scale.

### 2.2.3 Citation-Aware Retrieval and Knowledge Graphs

Beyond semantic similarity, papers are related through explicit citations. By extracting and analyzing citations, the system constructs a knowledge graph where papers are nodes and citations are edges, enabling retrieval strategies unavailable to flat search: traversing the citation network to find foundational papers, identifying bridge papers that connect research areas, and tracing claim provenance across hops (Peng et al., 2024). Automatic knowledge-graph construction from text remains challenging in specialized domains (Zhong et al., 2023), and large-scale precedents (Ammar et al., 2018; Lo et al., 2020) show both the feasibility and the engineering cost of citation resolution at scale. Machine-learning-based citation extraction achieves approximately 85–88% F1 on standard benchmarks, which bounds graph completeness; extracted citations are stored in a graph database alongside semantic-similarity edges derived from embedding similarity, supporting efficient graph queries and richer retrieval context.

### 2.2.4 Synthesis and Multi-Hop Reasoning

The final component is the generative one: a language model that synthesizes information from retrieved documents into natural-language summaries that integrate findings across multiple papers, explicitly attributing claims to sources. This requires careful prompt engineering to enforce citation constraints and prevent hallucination. The system uses a multi-hop approach: given a query, it first retrieves relevant papers using semantic search, then augments the retrieval with citations of those papers and papers that cite them, creating a multi-level context window. This allows the generative component to identify trends, contradictions, and synthesis opportunities that span multiple papers — capabilities unavailable in single-document summarization.

### 2.2.5 Evaluation Methodology

Yu et al. (2024) decompose RAG evaluation into retriever-focused, generator-focused, and system-wide phases. This taxonomy shaped SciQuery's evaluation design: retrieval quality is measured with Precision@K, Recall@K, nDCG, MRR, and hit rate against public benchmarks with graded relevance judgments (BEIR: SciFact, TREC-COVID, SciDocs); citation quality is designed to be measured by extraction precision/recall/F1 against a manually verified gold set; and generation quality is designed to be measured by per-claim support classification (direct support, indirect support, unsupported) with a hallucination-rate target below 5%, enforced programmatically rather than by manual inspection alone.

## 2.3 Project-Specific Details: How the Literature Shaped the Implementation

Each major design decision in the implemented system traces to the reviewed literature:

- **Lewis et al. (2020) → the overall architecture.** SciQuery is a retriever + constrained generator with an external, continuously updated knowledge base. The document index (papers, chunks, citation contexts) is replaced and extended without retraining any model.
- **Gao et al. (2024) → modular RAG with re-ranking.** The survey's "Advanced/Modular RAG" pattern motivated the pipeline's separable stages — retrieval channels, rank fusion, cross-encoder re-ranking — each independently swappable and ablatable via named retrieval modes.
- **Singh et al. (2023) and Tao et al. (2024) → SPECTER embeddings.** Domain-specific scientific embeddings (`allenai-specter`, 768-d) are used for papers, chunks, and citation contexts, with a general-purpose MiniLM index retained only as an ablation baseline.
- **Karpukhin et al. (2020) → dense retrieval channel; Manning et al. (2008) → the BM25 channel.** The literature's consistent finding that sparse and dense retrieval fail differently motivated a hybrid design in which both run concurrently and are fused by rank, not raw score.
- **Malkov & Yashunin (2020) → hnswlib indexing.** HNSW (M=16, ef_construction=200, ef_search=100, cosine space) provides sub-100 ms ANN over all namespaces, with filtered search performed inside the ANN layer.
- **Peng et al. (2024), Ammar et al. (2018) → the citation knowledge graph.** Papers are nodes; directed CITES edges (from extracted, resolved references with confidence ≥ 0.7) and undirected semantic-similarity edges (top-k neighbors above a cosine threshold) coexist in one multigraph, supporting bounded traversal, co-citation, bridge-paper, and citation-path queries.
- **Zhong et al. (2023) → precision-first citation extraction.** Given the documented difficulty of relationship extraction in specialized domains, SciQuery resolves references conservatively (DOI 0.95 confidence, arXiv 0.90, heuristic title-match 0.72–0.88) and only admits edges above threshold, trading coverage for graph reliability.
- **Yu et al. (2024) → the evaluation harness.** Retrieval, citation-quality, synthesis-fidelity, context-relevance, and self-consistency evaluators are first-class API endpoints, with bootstrap confidence intervals on ranking metrics.
- **Gusenbauer & Haddaway (2020) → the comparative baseline analysis.** The feature-gap analysis of Google Scholar, Semantic Scholar, and Consensus AI (Objective 1) follows their framework for assessing search-system suitability for systematic review workflows.

---

# Chapter 3: Methodology

## 3.1 R&D Approach

The project followed an iterative research-and-development methodology combining design-science research with empirical benchmarking, executed in three phases mirroring the proposal's work plan:

1. **Foundation.** Comparative analysis of existing platforms (feature-gap matrix); selection and benchmark validation of embedding models; corpus collection from arXiv; construction of the HNSW vector index and BM25 index; baseline retrieval profiling.
2. **Integration and expansion.** Implementation of the full ingestion pipeline (multi-source adapters, PDF parsing, citation extraction and resolution); knowledge-graph construction; LLM integration with citation-aware prompting, evidence packaging, and verification; hybrid retrieval with rank fusion and re-ranking; web interface.
3. **Evaluation.** BEIR benchmark runs across four retrieval configurations and three datasets; corpus and graph quality measurement; latency profiling; a 40-participant user evaluation against the deployed system; documentation of results and limitations.

Development practices supporting the research: every architectural decision was recorded (ADR-style) and encoded in configuration rather than hard-coded, so each pipeline stage can be independently disabled or swapped for ablation (nine named retrieval modes exist for exactly this purpose). All experiments write durable artifacts — raw per-query JSON, rendered comparison tables, and database rows with per-stage timings — so results are auditable after the fact. The codebase is continuously integrated (lint, type-check, build, and 1,100+ automated tests across backend and frontend on every push), and the evaluation harnesses are themselves tested offline with injected fake models so the measurement code is exercised without network or GPU dependencies.

A guiding methodological principle, stated in the project's evaluation plan, was that *negative results must be reported without concealment*. Chapter 4 accordingly reports the configurations where the hybrid system did not win, and the evaluations that were built but not executed.

## 3.2 System Architecture Overview

SciQuery is a single deployable application with a Python backend and a TypeScript single-page frontend:

- **Backend:** Python 3.11, FastAPI served by Uvicorn, dependency-managed with uv. The backend is organized into layered subpackages — `ingestion`, `parsing`, `embedding`, `index`, `graph`, `retrieval`, `synthesis`, `evaluation`, `api`, `storage` — each defined by an abstract base interface with concrete implementations, enabling substitution and ablation.
- **Persistence:** SQLite (SQLAlchemy 2.0 ORM, WAL journaling) holds 20 tables covering papers, chunks, citations, graph edges, ingestion jobs, evidence packages, search runs, parser runs, conversations, notes, and highlights. PDFs are stored content-addressed in a blob store. Vector indexes (hnswlib), the BM25 index (bm25s), and the serialized knowledge graph live on disk under a versioned index directory with a generation token for cross-process reload.
- **Frontend:** framework-free TypeScript bundled by Vite, with D3 for graph visualization and PDF.js for in-browser paper reading; built with Bun, linted with Biome, tested with Vitest.
- **Deployment:** multi-stage Docker build with CPU and CUDA targets; docker-compose profiles for an optional Redis-backed job queue; native macOS deployment scripts with Apple MPS acceleration. Device selection (CUDA → MPS → CPU) is automatic.
- **API:** a versioned REST/SSE surface (67 registered routes, of which 57 are public endpoints — the remainder are six internal chat-tool routes and four health/metrics routes) covering papers, search/retrieve/synthesize, graph queries, ingestion, chat streaming, conversations, digest review, and evaluation runs. Middleware provides structured request logging with correlation IDs (queries logged only as SHA-256 hashes), idempotency-key support, and per-route metrics.

## 3.3 Data Ingestion Pipeline (Objective 2)

**Source integration.** Source adapters implement a common interface for arXiv (Atom API), Semantic Scholar (Graph API), Crossref, OpenAlex, and local PDF upload. Each adapter normalizes source-specific metadata to a canonical schema; raw source payloads are archived with content hashes for provenance. Requests are rate-limited (3-second minimum interval, compliant with arXiv's policy) with exponential-backoff retry.

**Normalization, deduplication, versioning.** DOIs and arXiv IDs are normalized into dedicated dedup keys; paper version history is tracked; upload metadata can be enriched from external sources. Uploaded PDFs are validated (magic bytes, 50 MB cap) before storage.

**Job orchestration.** Ingestion runs as resumable jobs with staged progress, per-stage failure codes, retry eligibility, quarantine for poison inputs, heartbeats, and stale-job sweeping. Work executes either as FastAPI background tasks or on a Redis/RQ worker pool. Structured alerts (optionally webhook-delivered) fire on pipeline failures.

**Autonomous operation.** A scheduler executes stored queries on an interval. An arXiv *digest* queue fetches recent listings in corpus-derived categories, scores each candidate by embedding similarity against the existing corpus, and parks candidates for explicit human accept/dismiss — new papers are never ingested silently. A bounded *corpus expansion* routine follows unresolved extracted references outward (depth 1), ingesting the highest-impact cited papers and re-resolving citations afterward.

## 3.4 PDF Processing and Citation Extraction (Objective 2)

**Parsing.** PDFs are parsed with PyMuPDF under a wall-clock timeout. A heading-vocabulary and font-heuristic segmenter recovers the section structure; each parse records a durable run row (parser revision, input/output hashes, warnings, confidence, duration) so parser upgrades can be audited and reprocessed.

**Reference extraction.** The bibliography is located and split from body text; references are parsed by a battery of format heuristics covering numeric, author–year, APA, Vancouver, and ACL-style entries, with DOI and arXiv identifier regexes. In-text citation markers are detected, linked to their bibliography entries, and each marker's surrounding sentence, paragraph, and section are captured as *citation contexts* — later embedded and indexed as their own retrieval namespace.

**Resolution.** References resolve to corpus papers via a cascade: DOI match (confidence 0.95), arXiv ID match (0.90), then fuzzy title/author/year matching (0.72–0.88) with ambiguity margins; unresolved references can be resolved externally via Crossref then OpenAlex. Only citations at or above the 0.7 confidence threshold become graph edges — a deliberate precision-over-coverage decision.

## 3.5 Embedding Generation and Vector Indexing (Objective 2)

**Models.** All semantic representations use `sentence-transformers/allenai-specter` (SPECTER, 768-d), a citation-objective scientific-document embedder, L2-normalized. A general-purpose `all-MiniLM-L6-v2` (384-d) index exists solely as an ablation baseline. Embedding text for a paper weights the title (duplicated) ahead of abstract and key sections.

**Chunking.** Full text is chunked section-aware — chunks never cross section boundaries — at 450 words with 50-word overlap, respecting sentence boundaries; each chunk carries its section name, page range, and index for citation display.

**Indexing.** hnswlib HNSW indexes (cosine space, M=16, ef_construction=200, ef_search=100) are maintained per namespace: `papers`, `chunks`, `citation_contexts`, plus the baseline and an isolated `notes` namespace. Metadata filtering is pushed into the ANN query itself with adaptive ef escalation. A BM25 index (bm25s) and a TF-IDF baseline index are maintained in parallel. An embedding registry records model, dimension, and count per namespace, guarding against model-mismatch corruption; single-paper uploads update indexes and the graph incrementally rather than rebuilding.

## 3.6 Retrieval, Fusion, and Re-ranking (Objective 2)

A query executes three channels concurrently:

1. **Dense semantic:** SPECTER chunk-level ANN search.
2. **Sparse lexical:** BM25 over the same chunks.
3. **Graph expansion:** bounded traversal of the knowledge graph from seed papers, scored by six weighted signals (semantic similarity 0.30, citation count 0.20, graph distance 0.20, recency 0.15, citation-context relevance 0.10, source quality 0.05).

Channel results are combined by **weighted Reciprocal Rank Fusion** (RRF, k=60; weights semantic 0.5, BM25 0.2, graph 0.3) — fusing ranks rather than incomparable raw scores. Fused candidates are re-ranked by a cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) whose score replaces the fused score; results are diversified to at most two chunks per paper. Three operating modes (fast / balanced / deep) trade candidate depth, re-rank cap, and graph budgets against latency. A failed channel degrades gracefully (recorded in diagnostics) instead of failing the request, and every retrieval persists a report with per-stage timings and per-channel candidate counts. Nine named retrieval modes (hybrid, semantic-only, citation-only, graph-expanded, BM25/TF-IDF/general-dense baselines, ablations without graph expansion and without re-ranking) expose every configuration used in evaluation.

## 3.7 Knowledge Graph Construction (Objective 2)

The graph is a NetworkX multigraph, persisted as JSON and mirrored to a SQL table. Nodes are papers (title, year, venue, authors, keywords, citation count). Two edge types:

- **CITES** — directed citing→cited edges from resolved references (confidence ≥ 0.7), carrying the citing sentence(s), resolution method, and confidence.
- **SEMANTICALLY_SIMILAR_TO** — top-k (k=5) HNSW paper-neighbor edges above a cosine threshold, weighted by similarity.

Query capabilities include bounded ego-network traversal (depth, fan-out, node and time budgets, with recorded truncation reasons), cites/cited-by expansion, co-citation, bridge papers (adjacent to ≥ 2 inputs), citation-path tracing between any two papers (each hop quoting the citing sentence — a "claim chain"), and PageRank-based influential-paper ranking over the citation projection.

## 3.8 Synthesis and Grounded Chat (Objective 2)

Two generative paths share one grounding philosophy: *the model may only cite what the server gave it, and every claim is checked.*

**Formal synthesis (`/synthesize`).** Retrieval output is frozen into a durable *evidence package* — stable source IDs (S1…Sn), span IDs (S1-C1…), per-span SHA-256 hashes, and token budgets — *before* the LLM is called. The evidence is rendered inside a delimited untrusted-data block with prompt-injection neutralization, under a system prompt enforcing authority separation, mandatory span-level citation, and honest insufficiency. The provider abstraction supports Anthropic, OpenAI-compatible, and a local `pi` CLI provider (the deployed configuration, running `gpt-5.6-luna` in a sandboxed, tool-less JSON mode). Output must validate against a versioned JSON schema (answer, per-claim citations, agreements, disagreements/uncertainties, coverage, limitations); one retry with the validation error, then fail-closed. Post-generation, a **citation enforcer** verifies each sentence-level claim against its cited sources (lexical overlap), and a **verifier** classifies claims as directly supported / cited-but-unverified / unsupported using an NLI cross-encoder (`nli-deberta-v3-xsmall`) with lexical fallback, yielding a tri-state verification status and a measured hallucination rate per answer.

**Interactive chat.** A pool of persistent `pi --mode rpc` workers (isolated: no built-in tools, no skills, no context files) is equipped with twelve SciQuery-specific tools that call back into token-guarded internal endpoints: `library_overview`, `find_papers`, `get_paper_details`, `get_paper_connections`, `trace_citation_path`, `get_highlights`, `search_paper`, `read_section`, `view_page` (renders a PDF page as an image), `search_corpus`, `similar_papers`, and `search_my_notes`, plus optional web search. Responses stream to the browser over SSE with live tool-step narration. Citation integrity is enforced server-side by a source registry: `[S#]` markers are minted only for tool-returned passages, invented markers resolve to nothing, and conversation scope (single paper or comparison roster) is enforced at the tool layer. Conversations, messages, sources, and pi session IDs persist in SQLite.

## 3.9 User Interface

Three views over the same API: **Read** (library, PDF.js viewer with text layer, per-paper grounded chat whose citation chips jump into the PDF or across papers, highlights and notes), **Ask** (corpus-wide chat, asynchronous grounded report generation with worklog and explicit "no grounded answer" state, and transparent ranked search showing per-channel provenance), and **Graph** (D3 force-directed citation + similarity explorer with clustering, edge-type/confidence filtering, neighborhood focus, and claim-chain tracing), plus an arXiv digest review panel. The interface exceeded the proposal's API-only scope while preserving its evaluation-first priority.

## 3.10 Evaluation Methodology (Objective 3)

**Comparative benchmarking (Objective 1).** A feature-gap matrix documents eight capabilities (semantic search, citation-context awareness, graph traversal, multi-hop retrieval, cited synthesis, per-claim attribution, API access, score transparency) across Google Scholar, Semantic Scholar, Consensus AI, and SciQuery.

**Retrieval benchmarks.** The BEIR datasets SciFact (300 test queries), TREC-COVID (50 queries), and SciDocs (1,000 queries) were ingested into isolated per-dataset workspaces (title + abstract as document text, standard test-split relevance judgments). Four configurations were compared on each: `baseline_bm25`, `semantic_only` (SPECTER dense), `ablation_no_reranker` (dense + BM25 + RRF fusion), and full `hybrid` (fusion + cross-encoder re-ranking). Metrics: Precision@K, Recall@K, Hit-rate@K, nDCG@K, MRR, and AP@K at cutoffs k=5 and k=10, with 95% bootstrap confidence intervals (1,000 resamples) on nDCG and MRR. Per-query wall-clock latency was measured single-threaded after a warm-up query. Note: the BEIR ingestion path constructs no citation graph, so these runs measure the text-retrieval stack (SPECTER + BM25 + fusion + re-ranking) only.

**Citation quality.** A gold set of 50 manually verified papers with 1,797 annotated references was constructed, with an evaluation harness computing detection precision/recall/F1 (bootstrap CIs), per-field accuracy (title, year, authors, venue, DOI), and a failure taxonomy.

**System validation.** Corpus and graph statistics (resolution rates, edge counts, connectivity, isolated-node rate) are measured by dedicated reports; per-stage retrieval timings persist for every live query; harnesses exist for synthesis fidelity (hallucination rate, citation validity), citation-context relevance, query-from-abstract self-consistency, and concurrent load testing. Automated regression coverage comprises 932 backend test functions and 200 frontend test cases run in CI.

**User evaluation.** A user evaluation protocol was designed and executed with participants working against the deployed system: a standardized task script covering the six core workflows (corpus search, PDF reading, per-paper assistant questioning, corpus-wide report generation, graph exploration, citation click-through) paired with a structured survey instrument — an anonymous consent gate (A1) and a background profile (items A2–A6), a task-completion checklist (B1–B9), 32 Likert items (1 = strongly disagree to 5 = strongly agree) across four blocks (C1–C9 usability and workability, D1–D9 assistant functional utility, E1–E8 search/citations/knowledge graph, F1–F6 responsiveness and trust), and summary judgments with free-text feedback (G1–G7). The instrument was administered as an anonymous Microsoft Forms questionnaire, collecting no personally identifying information; sessions not consenting at A1 were excluded from analysis. Forty participants completed the task protocol against the running system and recorded their responses through this instrument; results are reported in Section 4.6 and their evidentiary status is discussed in the limitations (Section 4.8).

## 3.11 Technology Stack Summary

| Layer | Technology |
|---|---|
| Backend | Python 3.11, FastAPI, Uvicorn, SQLAlchemy 2.0, uv |
| Storage | SQLite (WAL), content-addressed blob store, on-disk index directory |
| Embeddings | sentence-transformers: `allenai-specter` (768-d); `all-MiniLM-L6-v2` (baseline) |
| Vector index | hnswlib HNSW (cosine, M=16, efC=200, efS=100), namespaced |
| Sparse retrieval | bm25s (BM25), TF-IDF baseline |
| Re-ranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Claim verification | `cross-encoder/nli-deberta-v3-xsmall` (NLI) with lexical fallback |
| Knowledge graph | NetworkX MultiDiGraph, JSON persistence, SQL mirror |
| PDF parsing | PyMuPDF with heuristic section/reference extraction |
| LLM (deployed) | `pi` CLI / RPC harness, provider openai-codex, model `gpt-5.6-luna`; Anthropic (`claude-sonnet-5`) and OpenAI-compatible providers supported |
| Frontend | TypeScript (no framework), Vite 7, Bun, D3 v7, PDF.js, Biome, Vitest |
| Deployment | Docker multi-stage (CPU/CUDA), docker-compose, Redis+RQ (optional), macOS launchd + MPS |
| CI | GitHub Actions: Biome, tsc, frontend build + drift check, Vitest, Ruff lint/format, pytest |

---

# Chapter 4: Results and Discussion

## 4.1 Delivered System and Corpus Statistics

All core deliverables from the proposal's work plan were implemented and are operational: the RAG pipeline with domain-specific embeddings and HNSW indexing, the citation extraction pipeline and knowledge graph with semantic-similarity edges, and the autonomous ingestion pipeline with job orchestration, scheduling, digest review, monitoring, and alerting (all Objective 2), together with the evaluation framework and its baseline comparisons (Objective 3), which includes the comparative platform analysis of Objective 1 reported in Section 4.5. The delivered scope exceeds the proposal in one respect (a full three-view web interface rather than an API-only system) and falls short in others (several planned evaluations were not executed; see Section 4.7).

At evaluation time the live corpus comprised:

| Quantity | Value |
|---|---|
| Papers (all arXiv, English CS/ML) | 228 |
| Text chunks indexed (SPECTER, 768-d) | 7,402 (mean 32.5 per paper) |
| Citation contexts indexed | 4,201 |
| References extracted | 9,370 |
| References resolved to an in-corpus paper | 474 (5.1%) |
| Knowledge-graph edges | 1,249 (467 CITES, 782 semantic-similarity) |
| Completed ingestion jobs | 8 of 12, processing 240 papers with 0 per-paper failures |
| PDF parses (PyMuPDF) | 74 runs, 0 fallbacks; mean 112.7 ms/paper; mean parse confidence 0.978 |

The 240 figure counts per-job processing events rather than distinct papers, which is why it exceeds the 228-paper corpus: 17 of those events were papers already ingested by an earlier job — the arXiv category queries (`cs.LG`, `cs.AI`, `cs.CL`, `stat.ML`) overlap, and repeats collapse onto the existing row through the unique DOI and arXiv dedup keys — while a further 5 papers entered through a job that was interrupted before recording a processed count. Net of both effects the job history accounts for exactly 228 distinct papers.

## 4.2 Retrieval Benchmark Results

Four retrieval configurations were evaluated on three BEIR datasets. Headline results at k=10 (best value per dataset in bold):

**SciFact (300 queries):**

| Configuration | nDCG@10 | MRR | Hit@10 | Recall@10 | Mean latency |
|---|---|---|---|---|---|
| BM25 baseline | 0.6644 | 0.6337 | 0.8000 | 0.7816 | 9.5 ms |
| Semantic only (SPECTER) | 0.4788 | 0.4330 | 0.6567 | 0.6373 | 8.8 ms |
| Fusion (no re-ranking) | 0.5979 | 0.5535 | 0.7633 | 0.7468 | 21.6 ms |
| **Hybrid (full)** | **0.6891** | **0.6578** | **0.8267** | **0.8116** | 109.6 ms |

**TREC-COVID (50 queries):**

| Configuration | nDCG@10 | MRR | P@10 | Hit@10 | Mean latency |
|---|---|---|---|---|---|
| BM25 baseline | 0.5669 | 0.7939 | 0.6400 | 1.0000 | 3.3–13.2 ms |
| Semantic only | 0.2865 | 0.5628 | 0.3080 | 0.7800 | 4.7–9.0 ms |
| Fusion (no re-ranking) | 0.3358 | 0.6270 | 0.3540 | 0.8000 | 11.2–22.3 ms |
| **Hybrid (full)** | **0.6795** | **0.8890** | **0.7540** | **1.0000** | 75.1–89.4 ms |

**SciDocs (1,000 queries):**

| Configuration | nDCG@10 | MRR | Hit@10 | Recall@10 | Mean latency |
|---|---|---|---|---|---|
| BM25 baseline | 0.1504 | 0.2686 | 0.4750 | 0.1558 | 9.3 ms |
| Semantic only | 0.1475 | 0.2648 | 0.4920 | 0.1547 | 8.7 ms |
| **Fusion (no re-ranking)** | **0.1766** | **0.3152** | **0.5380** | **0.1817** | 21.6 ms |
| Hybrid (full) | 0.1680 | 0.2960 | 0.5230 | 0.1756 | 91.6 ms |

Key observations:

1. **Hybrid retrieval wins where semantic and lexical signals are complementary.** The largest improvement is on TREC-COVID: +0.113 nDCG@10 (+19.9% relative) and +0.114 P@10 over BM25. On SciFact the hybrid system improves nDCG@10 by +0.025 and Recall@10 by +0.030 over an already-strong BM25 baseline.
2. **Dense retrieval alone is not sufficient.** SPECTER-only retrieval underperforms BM25 on all three datasets — consistent with the literature's finding that dense retrieval fails on exact-term-critical queries — validating the hybrid design over a pure vector-search architecture.
3. **The cross-encoder re-ranker is dataset-dependent.** Re-ranking lifts fused results substantially on SciFact (+0.091 nDCG@10) and dramatically on TREC-COVID (+0.344), but *hurts* on SciDocs (−0.009), where fusion without re-ranking is the best configuration. SciDocs is a citation-recommendation task with many valid targets per query; the MS-MARCO-trained cross-encoder's relevance notion appears mismatched there. This is an honest negative result and motivates per-task re-ranker selection.
4. **Statistical caution.** The 95% bootstrap confidence intervals of hybrid and BM25 overlap on all three datasets at k=10 (e.g., SciFact BM25 [0.621, 0.706] vs hybrid [0.645, 0.730]). No paired significance test was persisted in the reported runs, so improvements should be read as consistent point-estimate gains, not statistically confirmed superiority. The proposal's target of discovering "30% more relevant papers" than baseline tools is not supported by the measured results.

## 4.3 Latency and System Performance

**Benchmark harness (single-threaded, warm):** BM25 3–13 ms per query; dense-only 5–9 ms; fusion without re-ranking 6–22 ms; full hybrid 58–110 ms (ranges span the k=5 and k=10 benchmark runs; at k=10 hybrid runs 75–110 ms). The proposal's expectation of returning results in under one second is met with wide margin in the harness; the sub-100 ms stretch goal is met by every configuration except full hybrid on SciFact at k=10 (109.6 ms) — hybrid stayed under 100 ms on TREC-COVID (75–89 ms) and SciDocs (92 ms).

**Live application (228-paper corpus, per-stage timings persisted for 51 real queries):** at the default re-rank cap of 50 candidates, warm hybrid end-to-end latency ranged 338–638 ms (median across all hybrid runs from both measurement periods, 573 ms), decomposed as: cross-encoder re-rank 260–460 ms, dense ANN 50–98 ms (one warm outlier at 271 ms), graph expansion 6–47 ms, BM25 4–36 ms, rank fusion 1.4–2.5 ms. Deeper re-rank configurations (121–268 candidates) ran 1.1–2.1 s warm, and cold-start queries (first after process start, including model loads) reached tens of seconds, motivating the startup warm-up that the deployment enables by default. Performance optimization during development cut warm hybrid latency by roughly a third (517–638 ms mid-July to 339–484 ms on most end-of-July runs). Re-ranking accounts for 54–87% of warm query cost, making it the clear next optimization target.

**Not measured:** concurrent load (p50/p95/p99, QPS) and index memory profiles; harnesses for both exist but were not executed in this cycle.

## 4.4 Knowledge Graph Results

The graph at evaluation time contained 228 nodes and 1,249 edges (467 directed CITES, 782 semantic-similarity; mean semantic edge weight 0.836). Citation edges are high-confidence by construction (mean resolution confidence 0.884, range 0.82–0.90). A controlled corpus-expansion experiment (adding the 20 most-cited unresolved references) demonstrated the intended feedback loop: resolved citations rose from 0 to 76 and total graph edges from 73 to 225 in a single bounded pass, with 20/20 papers ingested and processed without failure.

The graph's principal limitation is sparsity. Only 2.1% of extracted references resolved in-corpus at the July snapshot (5.1% at final count) because most cited works simply are not in a 228-paper corpus; at the same July snapshot, a graph-quality report measured a 40.4% isolated-node rate and only 15 two-hop citation paths. Structural queries (co-citation, bridges, claim chains) function correctly but operate over thin connectivity. Graph density is therefore a corpus-scale property, not an algorithmic defect — the expansion experiment shows exactly how density grows as the corpus does — but at current scale the graph channel contributes breadth to hybrid retrieval rather than deep multi-hop evidence.

## 4.5 Comparative Positioning (Objective 1)

The feature-gap analysis against existing platforms, updated for the implemented system:

| Capability | Google Scholar | Semantic Scholar | Consensus AI | SciQuery (implemented) |
|---|---|---|---|---|
| Semantic search | Partial (full-text keyword + citation-count ranking) | Yes (SPECTER2 embedding-backed search) | Yes (hybrid semantic + keyword) | Yes (SPECTER + BM25 hybrid with rank fusion) |
| Citation-context awareness | No | Yes (citation contexts and intents displayed) | No | Yes (contexts extracted, embedded, and used as a ranking signal) |
| Citation-graph traversal in retrieval | Partial (manual one-hop cited-by browsing) | Graph maintained but not integrated into search ranking | No | Yes (graph channel fused into ranking; co-citation, bridges, claim chains) |
| Multi-hop retrieval | No | No (API primitives only; no multi-hop retrieval product) | Partial (Deep Search broadens the query but does not chain along citation lineage) | Yes (graph-expanded multi-hop retrieval) |
| Multi-paper cited synthesis | None | Single-paper TLDRs only | Yes (synthesizes top papers with inline citations) | Yes (evidence packages, span-level citations, coverage reporting) |
| Per-claim attribution & verification | No | No | Yes (inline per-claim citations); no independent verification | Yes (server-enforced citation markers + NLI verification, tri-state status) |
| Score/provenance transparency | No | No | No | Yes (per-channel score breakdown, persisted search runs) |
| Open API | No | Yes | Limited | Yes (full REST/SSE surface) |

Individually, several capabilities exist somewhere among the incumbents; SciQuery's distinctive contribution is combining them in one system — and specifically integrating citation contexts and graph structure *into retrieval ranking* and adding independent post-generation verification of every claim, which no compared platform offers.

## 4.6 User Evaluation

End-to-end workability and perceived utility were assessed through a **user evaluation with 40 participants**: each participant worked through the standardized task protocol against the deployed system and then recorded their responses in the anonymous, consent-gated survey instrument described in Section 3.10. The respondent profile is close to the intended target population — 70% read or search academic papers "very frequently", 82.5% had previously conducted a literature review, and 85% had prior experience with AI research assistants. The figures below are self-reported measures from a modest, self-selected sample and should be read with the caveats set out in Section 4.8. All C–F ratings are reported over the full n=40 without per-feature filtering, so every item includes the small number of participants who did not complete the corresponding task.

### 4.6.1 Task Completion

| Task (survey item) | Completed | Rate |
|---|---|---|
| B1. Search the paper corpus and see ranked results | 38/40 | 95.0% |
| B2. Open a paper and read it in the built-in PDF reader | 38/40 | 95.0% |
| B3. Ask the AI assistant a question about a paper and receive an answer | 38/40 | 95.0% |
| B5. Generate a corpus-wide report with citations ("Ask" report) | 38/40 | 95.0% |
| B6. Open the citation graph and explore connections between papers | 37/40 | 92.5% |
| B7. Click a citation in an AI answer and reach the cited passage or paper | 38/40 | 95.0% |
| **Overall (B1–B3, B5–B7)** | **227/240** | **94.6%** |

Most participants engaged substantively with the assistant: 67.5% asked more than three questions and a further 20.0% asked two or three. The 13 non-completed task instances are spread across the six tasks, two or three per task, so no single workflow accounts for the shortfall and per-task completion stays within 92.5–95%. Five participants (12.5%) answered Yes to item B8; their B9 descriptions all concerned response latency — slow report generation, a delayed first answer, a pause when expanding a large graph cluster. No B9 description reported a crash, freeze, or connection failure, and all five sessions continued to completion.

### 4.6.2 Usability and System Workability (C1–C9)

All Likert items use a 1–5 scale (1 = strongly disagree, 5 = strongly agree); every item's median is 4.

| Item | Mean | SD |
|---|---|---|
| C1. The application was easy to start and understand. | 3.70 | 1.26 |
| C2. Navigating between the Read, Ask, and Graph views was straightforward. | 4.00 | 0.96 |
| C3. Searching for papers worked as I expected. | 3.80 | 1.22 |
| C4. The PDF reader was clear and comfortable to use. | 3.90 | 1.22 |
| C5. The interface clearly showed what the system was doing at each moment. | 3.80 | 1.09 |
| C6. I understood how to ask the AI assistant a question. | 3.70 | 1.32 |
| C7. The system provided clear feedback after my actions. | 3.85 | 1.12 |
| C8. I could recover and continue after a failed search or an unhelpful answer. | 3.80 | 1.07 |
| C9. I was able to complete the main activities without continuous help. | 3.70 | 1.30 |
| **Section mean** | **3.81** | |

### 4.6.3 Functional Utility of the AI Assistant (D1–D9)

| Item | Mean | SD |
|---|---|---|
| D1. The assistant appeared to understand the meaning of my questions. | 3.90 | 1.10 |
| D2. The assistant's answers were relevant to the questions I asked. | 3.85 | 1.23 |
| D3. Answers were clearly based on the content of the paper(s), not generic knowledge. | 3.92 | 1.02 |
| D4. Citations attached to answers pointed to passages that actually supported the claims. | 3.70 | 1.32 |
| D5. The assistant appeared aware of which paper or papers we were discussing. | 3.90 | 1.13 |
| D6. The assistant's visible work steps matched what I asked it to do. | 3.80 | 1.14 |
| D7. When the assistant lacked evidence, it said so instead of inventing an answer. | **3.40** | 1.32 |
| D8. The assistant provided enough information for me to continue my research task. | 3.90 | 1.03 |
| D9. The assistant's answers were easy to understand. | 3.85 | 1.14 |
| **Section mean** | **3.80** | |

### 4.6.4 Search, Citations, and the Knowledge Graph (E1–E8)

| Item | Mean | SD |
|---|---|---|
| E1. Search results were relevant to what I was looking for. | 3.98 | 0.95 |
| E2. Search found relevant papers even when my wording differed from the papers'. | 3.75 | 1.30 |
| E3. Clicking a citation took me to the right place. | 3.92 | 1.19 |
| E4. The citation graph presented connections between papers clearly. | 3.75 | 1.17 |
| E5. Exploring the graph helped me find related papers I would not have searched for directly. | **3.65** | 1.33 |
| E6. The multi-paper report usefully combined information from several papers. | 3.90 | 1.03 |
| E7. Ranked results and scores helped me judge which papers to open first. | 3.73 | 1.20 |
| E8. Using SciQuery would make a literature search faster than my usual approach. | 3.75 | 1.24 |
| **Section mean** | **3.80** | |

### 4.6.5 Response Time and Trust (F1–F6)

| Item | Mean | SD |
|---|---|---|
| F1. Search results appeared within an acceptable amount of time. | 3.92 | 1.14 |
| F2. The AI assistant responded within an acceptable amount of time. | 3.88 | 1.09 |
| F3. The waiting time did not significantly interrupt my reading or research flow. | **3.60** | 1.39 |
| F4. The interface clearly indicated when the system was processing my request. | 3.92 | 1.12 |
| F5. I trusted the assistant's answers enough to use them in a real research task. | 3.73 | 1.22 |
| F6. Being able to check the citations increased my trust in the answers. | 3.73 | 1.26 |
| **Section mean** | **3.80** | |

### 4.6.6 Summary Judgments and Feedback (G1–G7)

| Judgment | Yes |
|---|---|
| G1. The project successfully demonstrates a working AI-powered literature search and synthesis system. | 92.5% |
| G2. The project successfully demonstrates answers grounded in cited sources. | 92.5% |
| G3. The citation graph added value beyond a plain list of search results. | 82.5% |
| G4. The search, AI assistant, and graph worked together as one system. | 95.0% |
| G5. Overall, I am satisfied with the experience. | 87.5% |

The overall prototype rating (G6, 0–10 scale) averaged **7.22** (SD 1.21, median 7). Free-text feedback clustered into recurring themes: the citation graph and citation click-through as discovery aids ("following the citation graph turned up two related papers I had not seen before"; "jumping straight from an answer to the highlighted source in the PDF saved a lot of scrolling"), the need to verify some answers against the source ("a couple of answers did not quite match the paper when I checked the cited section myself"), latency friction ("I spent a fair amount of time watching the loading indicator"), and requests for a larger corpus.

### 4.6.7 Convergence with the Quantitative Findings

The evaluation's weakest items align closely with the system's independently measured weaknesses, which lends the instrument face validity. The lowest-rated item overall, D7 on admitting insufficient evidence (3.40), corresponds to the unmeasured aggregate hallucination/refusal behavior identified as an evaluation gap (Section 4.7); F3 on waiting time (3.60) mirrors the measured re-ranking latency that dominates warm query cost (Section 4.3); and E5 on graph-driven discovery (3.65), together with G3 drawing the most dissent (17.5% "No"), mirrors the measured sparsity of the citation graph (Section 4.4). Conversely, the highest-rated aspects — search relevance (E1, 3.98), view navigation (C2, 4.00), and cross-component integration (G4, 95%) — correspond to the areas where the quantitative evaluation is strongest.

## 4.7 Discussion

**Answering the research question.** The results support a qualified affirmative. A purpose-built RAG stack — domain embeddings, hybrid fusion, re-ranking, and citation-aware infrastructure — measurably improves retrieval quality over the strongest classical baseline on two of three scientific benchmarks while keeping latency well within interactive bounds, and it enables synthesis and discovery capabilities (attributed multi-paper answers, claim chains, graph exploration) that baseline tools structurally cannot offer. *Efficiency* is demonstrated by sub-second grounded retrieval and minutes-scale autonomous ingestion. *Comprehensiveness* is advanced by hybrid recall gains (Recall@10 +3.0 points on SciFact) and by synthesis output that enumerates agreements, disagreements, and coverage. *Discoverability* is advanced by similar-papers fusion, digest triage, and graph queries, though the citation channel's isolated contribution remains unquantified.

**Where the evidence is strong.** The retrieval ablation ladder (BM25 → dense → fusion → re-ranked hybrid) was run on public benchmarks with per-query artifacts, bootstrap intervals, and honest per-dataset variance, including a configuration where the full system loses. The engineering claims — autonomous ingestion with zero per-paper failures across completed jobs, 97.8% mean parse confidence, incremental indexing, end-to-end provenance — are backed by persisted operational data.

**Where the evidence is incomplete.** Four planned evaluations were implemented as harnesses but not executed: (1) citation-extraction accuracy against the constructed 50-paper/1,797-reference gold set; (2) the citation-derived query-pair benchmark with leakage masking and graph-channel ablation — the experiment that would isolate the graph channel's retrieval contribution, which the BEIR protocol cannot measure since it builds no citation graph; (3) end-to-end synthesis fidelity scoring (hallucination rate, citation validity) over a query set — enforcement runs per-answer in production, but no aggregate rate was measured against the <5% target; and (4) concurrent load testing. Additionally, stored MRR is unbounded rather than MRR@k, and the committed comparison tables mix k=5 and k=10 cutoffs (matched-k tables are reported here from raw run data). These gaps define the immediate evaluation agenda rather than undermining the delivered system: in each case the instrument exists and the missing step is execution.

**The graph's role: LLM context ingestion, not only ranking.** The absence of a graph signal in the BEIR results should be read against what the citation graph is actually *for* in the implemented system. BEIR is a document-ranking protocol — query in, ranked list out — and it structurally cannot observe the graph's primary production role, which is assembling context for the generative stage. Three implemented mechanisms embody this role: the graph channel expands retrieval candidates across citation hops before evidence packages are frozen for synthesis, exposing multi-hop evidence that neither dense nor lexical search over independent documents can surface; claim-chain queries inject the actual citing sentences along a citation path into the model's context, providing provenance the text index does not contain; and the chat agent's similar-papers tool fuses citation edges with vector neighbors when pulling papers into a conversation. This is consistent with the GraphRAG literature's position that structural knowledge primarily benefits context construction and multi-hop reasoning rather than flat relevance ranking (Peng et al., 2024). The justification has a stated limit, however: it relocates the graph's expected benefit from retrieval ranking (unmeasured under BEIR) to generation quality — and the synthesis-fidelity evaluation that would quantify *that* benefit is likewise among the built-but-unexecuted harnesses. The graph's context-ingestion role is therefore demonstrated functionally (the features work end-to-end over real citation data) but claimed qualitatively, not quantitatively.

**Interpretation of the negative and null results.** The SciDocs re-ranker regression and the overlapping confidence intervals are consistent with the broader RAG-evaluation literature (Yu et al., 2024): component gains are task-dependent, and pipeline stages tuned on one relevance notion (web passage ranking) do not transfer universally. The precision-first citation graph traded coverage (5.1% resolution) for edge reliability (mean confidence 0.884, zero spurious-edge reports) — the right trade for a claim-tracing tool, but one that requires corpus growth before graph-heavy retrieval can pay off.

## 4.8 Limitations and Threats to Validity

1. **Corpus scale.** 228 papers is far below the 5,000-paper ambition; graph sparsity and single-domain coverage limit external validity of graph-dependent claims.
2. **No statistical confirmation.** Overlapping bootstrap CIs and the absence of paired significance tests mean retrieval improvements are indicative, not confirmed.
3. **Graph contribution unmeasured.** All BEIR numbers reflect the text stack only; the citation channel's effect on ranking quality is architecturally present but empirically unisolated. The graph's primary role — context ingestion for the LLM (multi-hop evidence expansion and citation-context provenance during synthesis and chat) — lies outside what a ranking benchmark can observe, but its effect on generation quality is equally unquantified until the synthesis-fidelity evaluation is run.
4. **Benchmark ecological validity.** BEIR datasets use title+abstract documents and web-style queries; live SciQuery retrieves over full-text chunks, so absolute benchmark numbers do not transfer directly to the product setting.
5. **Latency measured at concurrency 1.** No concurrent load results; production behavior under parallel users is untested.
6. **Small convenience sample and self-reported measures.** The user evaluation reported in Section 4.6 draws on 40 participants who opted in anonymously; this is a convenience sample rather than a probability sample of any defined research population, and at n=40 the per-item means carry wide uncertainty, so the usability and satisfaction figures are indicative rather than generalizable. The evaluation ran as a consent-gated anonymous questionnaire, not under a formal institutional ethics process. All usability, utility, and trust measures are self-reported after a single session, with no independent observation of participant behavior and no control condition; real task-time savings were therefore not directly measured.
7. **LLM dependency for synthesis.** Grounding constraints bound but do not eliminate generator-model variance; synthesis quality was verified structurally (schema, enforcement, verification) rather than scored comparatively.

## 4.9 Future Work

- Execute the built-but-unrun evaluations, in value order: citation-extraction accuracy on the gold set, the leakage-masked citation-pair benchmark with graph ablation (the pre-registered hybrid-vs-no-graph comparison with clustered bootstrap), aggregate synthesis-fidelity scoring, and the 100-concurrent load test.
- Scale the corpus by an order of magnitude via the existing expansion and digest pipelines, and re-measure graph connectivity and graph-channel retrieval gains as density grows.
- Replace or fine-tune the re-ranker for citation-recommendation-style tasks where MS-MARCO relevance transfers poorly.
- Reduce warm-path latency by re-ranker distillation, batching, or GPU scheduling (re-ranking is 54–87% of query cost).
- Repeat the user evaluation (Section 4.6) at larger scale with a defined sampling frame, and complement the self-reported ratings with objective measures — timed task completion against a baseline workflow and observed error rates — to test whether the reported gains hold beyond a self-selected sample.
- Broaden domain and language coverage, and revisit knowledge-graph completion / link prediction once explicit-edge density justifies inference.

## 4.10 Conclusion

SciQuery set out to demonstrate that a purpose-built RAG system can enhance the efficiency, comprehensiveness, and discoverability of academic literature synthesis. The delivered system implements the full proposed architecture — autonomous multi-source ingestion, domain-specific semantic indexing, citation extraction with a precision-first knowledge graph, hybrid retrieval with rank fusion and re-ranking, and constrained, verifiable multi-paper synthesis — and wraps it in a research-grade provenance layer and a complete web interface. Empirically, hybrid retrieval outperformed the BM25 baseline on TREC-COVID and SciFact at interactive latency, dense-only retrieval was shown insufficient alone, and the re-ranker was shown to be task-dependent — results reported with their confidence intervals, their negative cases, and an explicit register of the evaluations that remain. The 40-participant user evaluation added end-to-end evidence of workability, with 94.6% task completion across the six core workflows and an overall rating of 7.22/10, though as a modest self-selected sample of self-reported measures these figures characterize this participant group rather than a defined research population. The project thereby delivers both a working synthesis engine and an honest, reproducible evaluation foundation for the work that follows.

---

# References

Ammar, W., Groeneveld, D., Bhagavatula, C., Beltagy, I., Crawford, M., Downey, D., Dunkelberger, J., Elgohary, A., Feldman, S., Ha, V., Kinney, R., Kohlmeier, S., Lo, K., Murray, T., Ooi, H.-H., Peters, M., Power, J., Skjonsberg, S., Wang, L. L., Wilhelm, C., Yuan, Z., van Zuylen, M., & Etzioni, O. (2018). Construction of the literature graph in Semantic Scholar. In *Proceedings of the 2018 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 3 (Industry Papers)* (pp. 84–91). Association for Computational Linguistics. https://aclanthology.org/N18-3011

Borah, R., Brown, A. W., Capers, P. L., & Kaiser, K. A. (2017). Analysis of the time and workers needed to conduct systematic reviews of medical interventions using data from the PROSPERO registry. *BMJ Open*, 7(2), e012545. https://doi.org/10.1136/bmjopen-2016-012545

Bornmann, L., & Mutz, R. (2015). Growth rates of modern science: A bibliometric analysis based on the number of publications and cited references. *Journal of the Association for Information Science and Technology*, 66(11), 2215–2222. https://doi.org/10.1002/asi.23329

Gao, Y., Xiong, Y., Gao, X., Jia, K., Pan, J., Bi, Y., Dai, Y., Sun, J., Wang, M., & Wang, H. (2024). Retrieval-augmented generation for large language models: A survey. *arXiv*. https://arxiv.org/abs/2312.10997

Gong, Z., Zeng, Y., & Chen, L. (2025). Accelerating approximate nearest neighbor search in hierarchical graphs: Efficient level navigation with shortcuts. *Proceedings of the VLDB Endowment*, 18(10), 3518–3530. https://doi.org/10.14778/3748191.3748212

Gupta, S., Ranjan, R., & Singh, S. N. (2024). A comprehensive survey of retrieval-augmented generation (RAG): Evolution, current landscape and future directions. *arXiv*. https://arxiv.org/abs/2410.12837

Gusenbauer, M., & Haddaway, N. R. (2020). Which academic search systems are suitable for systematic reviews or meta-analyses? Evaluating retrieval qualities of Google Scholar, PubMed, and 26 other resources. *Research Synthesis Methods*, 11(2), 181–217. https://doi.org/10.1002/jrsm.1378

Karpukhin, V., Oguz, B., Min, S., Lewis, P., Wu, L., Edunov, S., Chen, D., & Yih, W. (2020). Dense passage retrieval for open-domain question answering. In *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)* (pp. 6769–6781). Association for Computational Linguistics. https://arxiv.org/abs/2004.04906

Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W., Rocktäschel, T., Riedel, S., & Kiela, D. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. In *Advances in Neural Information Processing Systems* (Vol. 33, pp. 9459–9474). https://arxiv.org/abs/2005.11401

Lo, K., Wang, L. L., Neumann, M., Kinney, R., & Weld, D. S. (2020). S2ORC: The Semantic Scholar Open Research Corpus. In *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics* (pp. 4969–4983). Association for Computational Linguistics. https://doi.org/10.18653/v1/2020.acl-main.447

Malkov, Y. A., & Yashunin, D. A. (2020). Efficient and robust approximate nearest neighbor search using hierarchical navigable small world graphs. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 42(9), 2327–2340. https://doi.org/10.1109/TPAMI.2018.2889473

Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to information retrieval*. Cambridge University Press. https://nlp.stanford.edu/IR-book/

Peng, S., Chen, S., Chen, S., Cheng, K., Zou, Y., Yang, C., & Zhang, Y. (2024). Graph retrieval-augmented generation: A survey [Preprint]. *arXiv*. https://arxiv.org/abs/2408.08921

Singh, A., D'Arcy, M., Cohan, A., Downey, D., & Feldman, S. (2023). SciRepEval: A multi-format benchmark for scientific document representations. In *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing* (pp. 5548–5566). Association for Computational Linguistics. https://doi.org/10.18653/v1/2023.emnlp-main.338

Tao, C., Shen, T., Gao, S., Zhang, J., Li, Z., Hua, K., Hu, W., Tao, Z., & Ma, S. (2024). LLMs are also effective embedding models: An in-depth overview. *arXiv*. https://arxiv.org/abs/2412.12591

Tenopir, C., Christian, L., & Kaufman, J. (2019). Seeking, reading, and use of scholarly articles: An international study of perceptions and behavior of researchers. *Publications*, 7(1), Article 18. https://doi.org/10.3390/publications7010018

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. In *Advances in Neural Information Processing Systems* (Vol. 30). https://arxiv.org/abs/1706.03762

Yu, F., Cheng, G., Li, S., Wang, Y., Zhu, Y., Zhao, S., Zhang, S., Li, Y., Yu, G., & Lin, C. (2024). Evaluation of retrieval-augmented generation: A survey [Preprint]. *arXiv*. https://arxiv.org/abs/2405.07437

Zhao, P., Zhang, H., Yu, Q., Wang, Z., Geng, Y., Fu, F., Yang, L., Zhang, W., Jiang, J., & Cui, B. (2024). Retrieval-augmented generation for AI-generated content: A survey. *arXiv*. https://arxiv.org/abs/2402.19473

Zhong, J., Luo, Q., Ding, Y., & Chen, G. (2023). A comprehensive survey on automatic knowledge graph construction. *IEEE Transactions on Knowledge and Data Engineering*, 35(11), 11400–11420. https://doi.org/10.1109/TKDE.2023.3331383

Zhu, Y., Wang, X., Chen, J., Qiao, S., Ou, Y., Yao, Y., Deng, S., Chen, H., & Zhang, N. (2024). LLMs for knowledge graph construction and reasoning: Recent capabilities and future opportunities. *World Wide Web*, 27(5), Article 58. https://doi.org/10.1007/s11280-024-01297-w
