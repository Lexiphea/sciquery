# Proposal analysis and implementation interpretation

## Page-range summary

| Pages | Proposal content | Implementation treatment |
|---|---|---|
| 4–5 | abstract, architecture, objectives, ambitious outcomes | translated to product hypothesis, separate search/synthesis SLO, measurable gates |
| 6–10 | background, research question/objectives, scope/limitations | domain/scope requirements; explicit English/CS boundary; no advanced graph reasoning |
| 12–27 | literature review table | used as rationale, not as implementation authority; current official docs supplement technology details |
| 28–30 | semantic search, citation graph, synthesis/multi-hop findings | retrieval/graph/synthesis designs and ablations |
| 31–37 | relevancy discussion and diagrams | captured as modular RAG, reranking, graph paths, HNSW; no direct reuse of embedded figures |
| 38–43 | methodology, comparison matrix, embeddings/index/rerank/PDF/graph/source | detailed pipeline and contracts |
| 43–46 | retrieval/citation/usability evaluation and expected deliverables | evaluation framework, metrics, gold/audit/load design, release gates |
| 47–48 | original timeline/work plan diagrams | deliberately not used as schedule; converted to phase gates per user instruction |
| 49–51 | risk register | expanded and operationalized with triggers/contingencies/runbooks |
| 52–54 | references | retained in source PDF; current official sources added separately |

## Material corrections/clarifications

- The proposal alternates between three and four objectives. The implementation uses four workstreams and maps all stated deliverables.
- “LLMs” are not used for embedding generation by definition; local domain-specific embedding models are represented separately from the generative provider.
- HNSW can support fast retrieval, but sub-millisecond or sub-second behavior cannot be assumed from literature alone; it must be measured on the actual filters/index/hardware.
- Citation-context-to-abstract cosine similarity is a diagnostic, not a direct quality ground truth.
- A citation-derived positive does not imply all non-cited papers are irrelevant; qrels and interpretation remain cautious.
- Human expert annotation is system evaluation and should follow institutional guidance; the archive avoids assuming that “not a participant study” automatically removes all governance obligations.
- The proposal's platform comparison claims are treated as hypotheses/background; current competitor capabilities would need a separately dated verification study.

## Coverage conclusion

Every implementable method, expected deliverable, limitation, evaluation item, and risk in the proposal has a mapped specification. The original timeline is the only substantial section intentionally not carried forward as a schedule, by user instruction; its work packages are preserved in phase-gate form.
