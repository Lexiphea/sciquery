// Derived Neo4j projection. PostgreSQL remains canonical.
CREATE CONSTRAINT paper_id_unique IF NOT EXISTS FOR (p:Paper) REQUIRE p.paper_id IS UNIQUE;
CREATE INDEX paper_arxiv_id IF NOT EXISTS FOR (p:Paper) ON (p.arxiv_id);
CREATE INDEX paper_year IF NOT EXISTS FOR (p:Paper) ON (p.year);

// Upsert paper batch (parameters: $rows)
UNWIND $rows AS row
MERGE (p:Paper {paper_id: row.paper_id})
SET p.arxiv_id = row.arxiv_id,
    p.title = row.title,
    p.year = row.year,
    p.primary_category = row.primary_category,
    p.canonical_revision = row.canonical_revision,
    p.snapshot_ids = row.snapshot_ids;

// Upsert high-confidence citation edges.
UNWIND $rows AS row
MATCH (a:Paper {paper_id: row.citing_paper_id})
MATCH (b:Paper {paper_id: row.cited_paper_id})
MERGE (a)-[r:CITES {citation_edge_id: row.citation_edge_id}]->(b)
SET r.confidence = row.confidence,
    r.reference_id = row.reference_id,
    r.citing_version_id = row.citing_version_id,
    r.resolver_method = row.resolver_method,
    r.canonical_revision = row.canonical_revision,
    r.active = true;

// Upsert semantic edges for an immutable build.
UNWIND $rows AS row
MATCH (a:Paper {paper_id: row.from_paper_id})
MATCH (b:Paper {paper_id: row.to_paper_id})
MERGE (a)-[r:SEMANTICALLY_SIMILAR {semantic_edge_id: row.semantic_edge_id}]->(b)
SET r.similarity = row.similarity,
    r.model_id = row.model_id,
    r.build_id = row.build_id,
    r.active = row.active;

// Bounded one-hop citation expansion from seed IDs.
MATCH (seed:Paper)
WHERE seed.paper_id IN $seed_ids
CALL {
  WITH seed
  MATCH (seed)-[r:CITES]-(neighbor:Paper)
  WHERE r.active = true AND r.confidence >= $min_confidence
  RETURN neighbor, r
  ORDER BY r.confidence DESC
  LIMIT $per_seed_limit
}
RETURN DISTINCT neighbor.paper_id AS paper_id,
       max(r.confidence) AS edge_confidence
LIMIT $node_budget;

// Intersection query: papers citing both A and B.
MATCH (p:Paper)-[:CITES]->(a:Paper {paper_id: $paper_a})
MATCH (p)-[:CITES]->(b:Paper {paper_id: $paper_b})
RETURN p.paper_id, p.title
LIMIT $limit;
