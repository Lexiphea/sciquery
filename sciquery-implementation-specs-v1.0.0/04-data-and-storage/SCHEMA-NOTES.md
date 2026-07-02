# Canonical schema implementation notes

The logical DDL uses `vector(768)` as a reference dimension because PostgreSQL requires a fixed dimension for the shown HNSW index. The production migration must derive the dimension from the selected primary model and either use one table per representation profile or an unconstrained `vector` column plus per-profile expression/partial indexes. Mixing dimensions in one active index is forbidden.

## Recommended vector-table strategy

For the capstone, select one primary embedding dimension and create:

- `paper_embedding_primary` for title+abstract paper retrieval;
- `chunk_embedding_primary` for evidence passage retrieval;
- optional `citation_context_embedding_primary` for analysis.

This is simpler and safer than a universal polymorphic vector table. The logical `embedding` table remains useful as a conceptual contract.

## PostgreSQL graph fallback

One-hop citations use indexed `citation_edge` lookups. Two-hop exploration uses a recursive CTE with a strict depth, node count, and statement timeout. Neo4j is preferred for full-profile traversal experiments, but PostgreSQL remains sufficient for mandatory bounded behavior.

## Full-text search

The reference chunk table creates an English `tsvector`. Paper-level lexical search should combine weighted title (`A`), abstract (`B`), headings (`C`), and body chunks (`D`) in a materialized search document. PostgreSQL FTS is the core-profile implementation; OpenSearch supplies the formal BM25 baseline and optional hybrid projection.

## Migration rules

- All schema changes are backwards compatible for one release window where practical.
- Large indexes are built concurrently outside a transaction.
- Enum additions are additive; enum removal uses a replacement type migration.
- Destructive migrations require backup, dry-run counts, and an ADR.
- Application startup must not automatically run destructive migrations.
