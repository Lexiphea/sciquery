# Glossary

| Term | Definition in SciQuery |
|---|---|
| Paper | Stable conceptual scholarly work identified primarily by base arXiv ID. |
| Paper version | Immutable arXiv version such as `2401.01234v2`, with its own source and processing lineage. |
| Artifact | Stored source or derived object: PDF, TEI XML, extracted text, parser report, or evidence package. |
| Chunk | Addressable text span tied to a version, section, page range, and character offsets. |
| Reference | Bibliographic entry parsed from a citing paper before or after resolution. |
| Citation edge | Directed relation from citing paper/version to cited paper with provenance and confidence. |
| Citation context | Sentence/paragraph around an in-text citation marker. |
| Semantic edge | Derived similarity relation between papers at a named model/index revision and threshold. |
| Corpus snapshot | Immutable membership list and processing/model configuration used for evaluation. |
| Dense retrieval | Vector similarity search over model-generated representations. |
| Sparse retrieval | Lexical retrieval using token statistics, PostgreSQL FTS, BM25, or TF-IDF. |
| RRF | Reciprocal Rank Fusion, used to combine rank positions from independent retrievers. |
| Reranker | Cross-encoder that scores a query-document pair after initial candidate retrieval. |
| Graph expansion | Bounded retrieval of citation neighbors from high-ranked seed papers. |
| Evidence package | Frozen set of chunks, metadata, and citation relationships passed to synthesis. |
| Claim | Atomic factual statement extracted from a synthesis response. |
| Claim citation | Link from a generated claim to one or more evidence spans. |
| ACP | Agent Client Protocol, the JSON-RPC protocol used by the local agent gateway. |
| Pi RPC | Pi's process-integration protocol used behind the `pi-acp` adapter. |
| Trusted local profile | Single-user deployment where interactive subscription credentials and agent processes remain local. |
