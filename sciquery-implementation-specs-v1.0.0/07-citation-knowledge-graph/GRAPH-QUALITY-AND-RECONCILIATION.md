# Graph quality, monitoring, and reconciliation

## Quality metrics

- references per parsed paper and by venue/category/year;
- marker-to-reference linkage rate;
- exact/high/medium/ambiguous/unresolved resolution distribution;
- citation-edge precision/recall/F1 on gold data;
- edges per node, isolated-node rate, in/out degree distributions;
- fraction of edges with one or more citation contexts;
- semantic-edge degree and similarity distributions;
- PostgreSQL-to-Neo4j count/hash/sample consistency;
- graph expansion candidate yield and graph-only relevance.

## Anomaly detection

Flag papers with extreme references, all references resolving to one target, impossible years, self-citation identity conflicts, repeated identical raw references, unusually high semantic degree, or projection degree materially different from canonical.

## Reconciliation jobs

- `graph_edge_reconcile`: compare active canonical edges with projection IDs/revisions.
- `orphan_reference_reconcile`: references marked resolved without active resolution/edge.
- `context_linkage_reconcile`: marker references to missing bibliography IDs.
- `semantic_build_reconcile`: active edges point to active build and snapshot members.
- `projection_watermark_reconcile`: outbox watermark and graph checkpoint alignment.

Reconciliation emits repair commands but does not silently delete canonical evidence. Repair actions are audited.

## Graph rebuild

Create a new projection namespace/database, stream canonical rows in deterministic ID order, validate constraints/counts/sample paths, run a fixed graph query suite, then switch configuration/alias. Retain the previous projection until rollback window expires.
