# Citation and semantic graph model

## Canonical graph

Nodes are canonical papers. Version details remain on edge provenance and node metadata. This keeps scholarly identity stable while allowing a citation from a specific citing version.

### Edge types

- `CITES`: explicit resolved bibliographic reference; directed.
- `SEMANTICALLY_SIMILAR`: derived model-specific relation; stored as directed top-neighbor edges even when similarity is symmetric, because neighborhood selection/rank is source-specific.

The two types are never collapsed. UI and ranking expose them distinctly.

## Node properties used in projection

`paper_id`, base arXiv ID, canonical title, active version year/date, primary/all categories, readiness, snapshot membership, canonical revision. Full abstract/body are not required in Neo4j.

## Citation edge properties

`citation_edge_id`, citing version, reference ID, confidence/tier, resolver method/revision, active flag, marker/context counts, canonical revision. Citation context text stays canonical in PostgreSQL/object storage; graph can store context IDs or short safe snippets if justified.

## Semantic edge generation

For each active paper representation in a sealed snapshot:

1. retrieve top N neighbors excluding self;
2. apply a similarity threshold and reciprocal/degree controls;
3. limit outgoing edges per paper;
4. record rank, similarity, model, preprocessing, snapshot, and build;
5. validate degree distribution and category/year biases;
6. activate the immutable edge build only after report approval.

A global threshold such as 0.80 is not assumed. The threshold is selected from pilot distributions and retrieval ablation.

## Graph projection consistency

Each projected node/edge includes canonical revision. Projection workers upsert and deactivate superseded edges. A reconciliation query compares counts and sampled hashes against PostgreSQL. Search responses include graph projection watermark/build ID.

## Supported graph queries

- outgoing/incoming citations for a paper;
- one-hop neighbors of seed papers;
- bounded two-hop paths;
- papers cited by multiple seeds;
- co-citation and bibliographic coupling diagnostics computed under budgets;
- intersection: papers citing both A and B;
- graph contribution paths for search explanations.

Unsupported: arbitrary unbounded path queries, graph completion, influence causality claims, or inferred “hidden citations.”
