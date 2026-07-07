# Baseline Comparison for SciQuery Evaluation

This document establishes a baseline for evaluating SciQuery against three
established academic search and synthesis platforms as of mid-2026: Google
Scholar, Semantic Scholar (site and Academic Graph API), and Consensus. The
goal is to define, in advance of running the benchmark, where SciQuery is
expected to differ from existing tools and which categories of failure each
baseline is likely to exhibit on the multi-hop query set.

The per-platform failure predictions below are analysis derived from each
platform's documented capabilities. They are not tested results. They frame
which benchmark items are worth close inspection once the harness runs against
live systems or captured outputs.

## Methodology

The benchmark under evaluation is the 20-query set in
`data/benchmarks/multihop_queries.json`. Every query is a compositional,
lineage-oriented research question. Each asks the system to connect two or more
papers through a method genealogy and to explain what changed between them. For
example, `mh-004` asks how Faster R-CNN built on Fast R-CNN and R-CNN and which
component replaced selective search, and `mh-013` asks how BERT's pretraining
objectives built on ELMo and the Transformer encoder while departing from
GPT-style left-to-right modeling.

Every item in the set declares the same expected capability profile:
`semantic_search`, `citation_traversal`, `multi_hop`, `synthesis`, and
`citation_attribution`. In other words, a fully correct answer requires a
platform to (1) find the relevant papers by meaning rather than exact keywords,
(2) follow the citation edges that connect predecessor and successor work,
(3) chain retrieval across more than one hop, (4) synthesize a single grounded
answer, and (5) attribute each claim to a specific source.

The queries vary in difficulty. Items labeled easy involve two or three closely
linked papers in a well-known lineage (`mh-001`, `mh-003`, `mh-004`, `mh-011`).
Items labeled hard span more papers or require reconciling competing method
families, such as `mh-007` (AlphaGo combining MCTS with policy and value
networks), `mh-012` (VAEs, GANs, and adversarial autoencoders), and `mh-015`
(SimCLR and MoCo against earlier instance discrimination). Difficulty affects
how many hops and how much synthesis a correct answer needs, which in turn
sharpens the gaps described below.

To compare platforms we map the five declared query capabilities onto the eight
capability columns used in the gap matrix. `semantic_search` maps directly.
`citation_traversal` maps to `citation_context_awareness` and
`citation_graph_traversal`. `multi_hop` maps to `multi_hop_retrieval`.
`synthesis` maps to `automated_cited_synthesis`. `citation_attribution` maps to
`citation_attribution_per_claim`. The remaining two columns, `structured_api_access`
and `retrieval_score_transparency`, are not required to answer a query but
matter for reproducible evaluation, so they are scored as well.

## Per-platform assessment

### Google Scholar

Strengths. Google Scholar has the broadest index of the three, covering
journal articles, preprints, theses, conference papers, and grey literature.
Its relevance ranking uses the full text of each document together with author,
venue, and citation counts, with citation count weighted heavily. It exposes a
"cited by" list and a "related articles" link for each result, which lets a
user perform one hop of citation navigation manually.

Observed limitations. Ranking is keyword and citation driven rather than
embedding driven, so it can miss papers that are semantically related but
lexically different. It performs no synthesis: results are a ranked list of
links, not an answer. It offers no claim-level attribution, no programmatic
multi-hop traversal, no official public API, and no exposed retrieval scores.

Likely benchmark behavior (analysis). Google Scholar would surface the
individual papers behind most queries when the query terms are close to the
paper titles, for example the R-CNN family for `mh-004` or ResNet and DenseNet
for `mh-003`. It would not produce a synthesized comparative answer for any of
the 20 items, because it does not synthesize at all. Queries phrased around a
concept rather than a title, such as `mh-010` (memory-augmented question
answering) or `mh-018` (neural topic models influenced by LDA), are also
exposed to missing semantic match, since the connecting papers may not share
surface terms with the query.

### Semantic Scholar

Strengths. Semantic Scholar uses citation-aware embeddings (SPECTER and
SPECTER2) to power semantic search and paper recommendations, so it retrieves
by meaning and can surface related work that keyword search would miss. It is
distinctive in modeling citation context: its data classifies citation intent
and flags highly influential citations, which is exactly the kind of signal the
`citation_traversal` capability rewards. The Academic Graph API exposes papers,
authors, venues, citations, references, and embeddings, and a recommendations
endpoint, which makes one hop of citation traversal programmatic.

Observed limitations. The platform does not generate a synthesized,
cross-paper answer. Its generative surface is the single-paper TLDR summary,
not a multi-document synthesis, and it provides no claim-level attribution
across sources. Citation and reference endpoints are one hop; there is no
built-in multi-hop retrieval that chains a lineage automatically. The API
returns citation counts and influential-citation counts but not relevance
scores, so retrieval transparency is partial.

Likely benchmark behavior (analysis). Semantic Scholar is the strongest
baseline on retrieval. For lineage queries it can locate the predecessor and
successor papers by embedding similarity and can confirm the citation edge
between two of them, which helps `mh-001`, `mh-003`, `mh-006`, and `mh-011`.
Its predicted failure on all 20 items is missing synthesis: it will not return
a single grounded answer that explains what changed between the papers. Items
that require chaining three or more papers, such as `mh-004` (R-CNN, Fast
R-CNN, Faster R-CNN) and `mh-013` (ELMo, Transformer, GPT, BERT), additionally
strain its one-hop traversal, since assembling the full chain requires repeated
manual API calls rather than a single multi-hop query.

### Consensus

Strengths. Consensus is built around synthesis. It uses a search-first
approach with semantic retrieval over the literature, then applies an LLM to
summarize the top papers into an answer. Its Pro Analysis produces a
high-level synthesis with inline citations and, where full text is available,
draws on the full paper rather than the abstract alone. Every response includes
at least one citation, claims link to real papers, and features such as the
claims and evidence table give per-claim supporting sources. This makes it the
only baseline with both `automated_cited_synthesis` and
`citation_attribution_per_claim`.

Observed limitations. Consensus does not traverse a citation graph. It
retrieves topically similar papers and synthesizes over them, but it does not
follow citation edges to reconstruct a method lineage, and it does not chain
retrieval along that lineage. Its Deep Search broadens the search but is not
citation-chain traversal. Synthesis quality is bounded by what the retrieved
set contains and, for papers without full text, by abstract-level information,
which its own documentation notes can miss nuance. There is no exposed raw
retrieval score, only proxy quality indicators, and public API access is
limited.

Likely benchmark behavior (analysis). Consensus is the strongest baseline on
producing an answer shaped like the benchmark expects: a synthesized, cited
comparison. Its predicted weakness is the traversal requirement. Queries whose
correctness depends on the explicit citation lineage rather than topical
co-occurrence are the exposed cases, for example `mh-005` (Mask R-CNN extending
Faster R-CNN, and RoIAlign versus RoIPool), `mh-014` (RoBERTa separating
optimization and data scale from architecture), and `mh-007` (AlphaGo's
dependence on earlier planning and value-learning ideas). For these, Consensus
may retrieve the endpoint papers and still under-support the specific lineage
claim, because it has no graph edge to justify the connection and, on
abstract-only sources, may miss the architectural detail the query targets.
This surfaces as weak citation support rather than missing synthesis.

## Gap matrix

Cell values are yes, partial, or no, with a short qualifier where useful. The
source-of-truth version is `reports/feature_gap_matrix.csv`.

| capability | google_scholar | semantic_scholar | consensus_ai | sciquery_target |
|---|---|---|---|---|
| semantic_search | partial (keyword + citation-count ranking) | yes (SPECTER2 embeddings) | yes (vector search) | yes (dense HNSW + BM25 hybrid) |
| citation_context_awareness | no (cited-by counts only) | yes (contexts, intents, influential citations) | no (cites sources, no context analysis) | yes (parsed per reference) |
| citation_graph_traversal | partial (manual one-hop links) | partial (one-hop via API) | no (no graph traversal) | yes (multi-hop networkx graph) |
| multi_hop_retrieval | no | no (API primitives only) | partial (Deep Search, not citation chains) | yes (graph-expanded) |
| automated_cited_synthesis | no | no (single-paper TLDRs) | yes (Pro Analysis) | yes (LLM-grounded, multi-paper) |
| citation_attribution_per_claim | no | no | yes (inline, claims/evidence table) | yes (claim-level) |
| structured_api_access | no (no official API) | yes (Academic Graph API) | partial (limited/enterprise) | yes (FastAPI) |
| retrieval_score_transparency | no (opaque ranking) | partial (citation counts only) | partial (meter and indicators) | yes (per-passage scores, ablations) |

## Implications for SciQuery evaluation

The benchmark harness annotates each failed query with one or more of four
labels: missing semantic match, missing synthesis, weak citation support, and
no graph traversal. Based on the assessment above, the expected distribution of
those annotations across baselines is as follows. These are analytic
predictions to be confirmed against captured outputs, not measured results.

Google Scholar. Expected to draw missing synthesis on all 20 queries, since it
returns links rather than answers. Expected no graph traversal on any query
requiring more than the single manual "cited by" hop, and weak citation support
throughout, since it offers no per-claim attribution. Missing semantic match
applies selectively to the concept-phrased items (`mh-010`, `mh-018`, and
similar) where the connecting papers do not share surface terms with the query.

Semantic Scholar. Expected to draw missing synthesis on all 20 queries. It
should rarely draw missing semantic match, because embedding-based retrieval is
its core strength. It is expected to draw no graph traversal specifically on the
three-plus-paper chains (`mh-004`, `mh-013`, and comparably long lineages),
where one-hop endpoints cannot assemble the full path in a single step.

Consensus. Expected to rarely draw missing synthesis or missing semantic match,
since synthesis and semantic retrieval are its strengths. Its characteristic
annotations are no graph traversal on every query, because it does not follow
citation edges, and weak citation support on the lineage-and-detail items
(`mh-005`, `mh-007`, `mh-014`, `mh-015`) where the correct answer depends on a
citation-justified connection or on full-text detail that abstract-level
synthesis can miss.

SciQuery is designed to cover all four failure modes: dense plus keyword
retrieval for semantic match, a multi-hop citation and semantic graph for
traversal, graph-expanded retrieval for the multi-hop chains, and LLM-grounded
synthesis with claim-level attribution for the answer. The value of this
baseline is therefore comparative. The evaluation should report not only
SciQuery's absolute scores but the specific queries where the graph traversal
and multi-hop stages change the outcome relative to a synthesis-only system like
Consensus and a retrieval-only system like Semantic Scholar.

## Verification notes

Grounded from vendor and reference sources: Google Scholar's full-text plus
citation-count ranking and its "cited by" and "related articles" links;
Semantic Scholar's SPECTER and SPECTER2 embeddings, citation-context and
intent classification, highly influential citations, and the Academic Graph and
recommendations API; Consensus's search-first synthesis, Pro Analysis over top
papers using full text when available, inline per-claim citations, claims and
evidence table, Consensus Meter, and its documented abstract-level limitation.

Inferred rather than directly verified: the precise per-query failure
predictions, which reason from documented capabilities and are labeled as
analysis; the boundary of Consensus's Deep Search as broad multi-step search
rather than citation-chain traversal; and the extent of any public Consensus
API, which appears limited and was not confirmed from a canonical API reference.
The Consensus help center page describing how the product works returned an
access error during research, so Consensus claims rely on its public feature and
changelog pages and secondary reviews rather than that single page.
