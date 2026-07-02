
-- SciQuery canonical schema (reference DDL)
-- PostgreSQL 16+ with pgvector. Production migrations should use Alembic and
-- explicit online-index procedures; this file is the normative logical model.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE EXTENSION IF NOT EXISTS citext;

CREATE TYPE paper_status AS ENUM ('ACTIVE','WITHDRAWN','DELETED');
CREATE TYPE processing_state AS ENUM (
  'DISCOVERED','POLICY_CHECKED','PDF_QUEUED','PDF_ACQUIRED','PDF_BLOCKED',
  'PARSE_QUEUED','PARSED','PARSE_PARTIAL','PARSE_FAILED','REFERENCES_EXTRACTED',
  'CHUNKED','EMBEDDED','PROJECTION_PENDING','READY','QUARANTINED','SUPERSEDED'
);
CREATE TYPE job_status AS ENUM ('QUEUED','RUNNING','RETRY_WAIT','SUCCEEDED','PARTIAL','FAILED','CANCELLED');
CREATE TYPE resolution_status AS ENUM ('UNRESOLVED','RESOLVED_EXACT','RESOLVED_HEURISTIC','AMBIGUOUS','REJECTED');
CREATE TYPE build_status AS ENUM ('PLANNED','BUILDING','VALIDATING','COMPLETED','FAILED','RETIRED');
CREATE TYPE synthesis_status AS ENUM (
  'QUEUED','ASSEMBLING_EVIDENCE','PROVIDER_RUNNING','VALIDATING_SCHEMA',
  'VERIFYING_CLAIMS','VERIFIED','PARTIAL','FAILED','CANCELLED','EXPIRED'
);
CREATE TYPE confidence_tier AS ENUM ('LOW','MEDIUM','HIGH','VERIFIED');

CREATE TABLE source_record (
  source_record_id uuid PRIMARY KEY,
  source text NOT NULL,
  source_key text NOT NULL,
  fetched_at timestamptz NOT NULL,
  adapter_revision text NOT NULL,
  request_fingerprint text NOT NULL,
  response_sha256 char(64) NOT NULL,
  artifact_id uuid,
  http_status integer,
  etag text,
  last_modified text,
  UNIQUE(source, source_key, response_sha256)
);

CREATE TABLE paper (
  paper_id uuid PRIMARY KEY,
  source text NOT NULL CHECK (source = 'arxiv'),
  source_key text NOT NULL,
  canonical_title text NOT NULL,
  title_normalized text NOT NULL,
  first_submitted_at timestamptz,
  current_version_id uuid,
  status paper_status NOT NULL DEFAULT 'ACTIVE',
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE(source, source_key)
);
CREATE INDEX ix_paper_title_trgm ON paper USING gin (title_normalized gin_trgm_ops);

CREATE TABLE paper_version (
  paper_version_id uuid PRIMARY KEY,
  paper_id uuid NOT NULL REFERENCES paper(paper_id),
  source_version_key text NOT NULL,
  version_number integer NOT NULL CHECK (version_number >= 1),
  title text NOT NULL,
  abstract text,
  comments text,
  journal_reference text,
  primary_category text,
  submitted_at timestamptz,
  updated_at timestamptz,
  license_uri text,
  abstract_url text NOT NULL,
  pdf_url text NOT NULL,
  metadata_sha256 char(64) NOT NULL,
  source_record_id uuid REFERENCES source_record(source_record_id),
  is_withdrawn boolean NOT NULL DEFAULT false,
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE(source_version_key),
  UNIQUE(paper_id, version_number)
);
ALTER TABLE paper ADD CONSTRAINT fk_paper_current_version
  FOREIGN KEY (current_version_id) REFERENCES paper_version(paper_version_id) DEFERRABLE INITIALLY DEFERRED;
CREATE INDEX ix_paper_version_paper ON paper_version(paper_id, version_number DESC);
CREATE INDEX ix_paper_version_updated ON paper_version(updated_at DESC);

CREATE TABLE author (
  author_id uuid PRIMARY KEY,
  display_name text NOT NULL,
  normalized_name text NOT NULL,
  orcid text,
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX ix_author_name_trgm ON author USING gin (normalized_name gin_trgm_ops);
CREATE UNIQUE INDEX ux_author_orcid ON author(orcid) WHERE orcid IS NOT NULL;

CREATE TABLE paper_version_author (
  paper_version_id uuid NOT NULL REFERENCES paper_version(paper_version_id) ON DELETE CASCADE,
  author_id uuid NOT NULL REFERENCES author(author_id),
  author_order integer NOT NULL CHECK(author_order >= 1),
  source_name text NOT NULL,
  affiliations jsonb NOT NULL DEFAULT '[]'::jsonb,
  PRIMARY KEY(paper_version_id, author_order),
  UNIQUE(paper_version_id, author_id, author_order)
);

CREATE TABLE paper_category (
  paper_version_id uuid NOT NULL REFERENCES paper_version(paper_version_id) ON DELETE CASCADE,
  category text NOT NULL,
  is_primary boolean NOT NULL DEFAULT false,
  PRIMARY KEY(paper_version_id, category)
);
CREATE INDEX ix_paper_category_category ON paper_category(category, paper_version_id);

CREATE TABLE external_identifier (
  external_identifier_id uuid PRIMARY KEY,
  entity_type text NOT NULL CHECK(entity_type IN ('PAPER','PAPER_VERSION','REFERENCE','AUTHOR')),
  entity_id uuid NOT NULL,
  scheme text NOT NULL,
  value text NOT NULL,
  normalized_value text NOT NULL,
  source text NOT NULL,
  confidence numeric(5,4) CHECK(confidence BETWEEN 0 AND 1),
  UNIQUE(entity_type, entity_id, scheme, normalized_value)
);
CREATE INDEX ix_external_identifier_lookup ON external_identifier(scheme, normalized_value);

CREATE TABLE artifact (
  artifact_id uuid PRIMARY KEY,
  paper_version_id uuid REFERENCES paper_version(paper_version_id),
  artifact_type text NOT NULL,
  object_key text NOT NULL UNIQUE,
  sha256 char(64) NOT NULL,
  byte_size bigint NOT NULL CHECK(byte_size >= 0),
  content_type text NOT NULL,
  classification text NOT NULL,
  source_uri text,
  processor_revision text,
  retention_class text NOT NULL,
  metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX ix_artifact_paper_version ON artifact(paper_version_id, artifact_type);

CREATE TABLE processing_generation (
  processing_generation_id uuid PRIMARY KEY,
  paper_version_id uuid NOT NULL REFERENCES paper_version(paper_version_id),
  generation_number integer NOT NULL CHECK(generation_number >= 1),
  state processing_state NOT NULL,
  readiness_policy_version text NOT NULL,
  active boolean NOT NULL DEFAULT false,
  quality_flags jsonb NOT NULL DEFAULT '[]'::jsonb,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE(paper_version_id, generation_number)
);
CREATE UNIQUE INDEX ux_processing_active ON processing_generation(paper_version_id) WHERE active;
CREATE INDEX ix_processing_state ON processing_generation(state, updated_at);

CREATE TABLE parser_run (
  parser_run_id uuid PRIMARY KEY,
  processing_generation_id uuid NOT NULL REFERENCES processing_generation(processing_generation_id),
  parser_name text NOT NULL,
  parser_revision text NOT NULL,
  profile_hash char(64) NOT NULL,
  input_artifact_id uuid NOT NULL REFERENCES artifact(artifact_id),
  input_sha256 char(64) NOT NULL,
  output_artifact_id uuid REFERENCES artifact(artifact_id),
  status text NOT NULL,
  started_at timestamptz NOT NULL,
  completed_at timestamptz,
  duration_ms integer,
  warnings jsonb NOT NULL DEFAULT '[]'::jsonb,
  quality_report jsonb NOT NULL DEFAULT '{}'::jsonb,
  UNIQUE(processing_generation_id, parser_name, parser_revision, profile_hash, input_sha256)
);

CREATE TABLE document_section (
  section_id uuid PRIMARY KEY,
  processing_generation_id uuid NOT NULL REFERENCES processing_generation(processing_generation_id) ON DELETE CASCADE,
  parent_section_id uuid REFERENCES document_section(section_id),
  ordinal integer NOT NULL,
  level integer NOT NULL,
  heading text,
  normalized_heading text,
  page_start integer,
  page_end integer,
  char_start bigint NOT NULL,
  char_end bigint NOT NULL CHECK(char_end >= char_start),
  UNIQUE(processing_generation_id, ordinal)
);

CREATE TABLE document_chunk (
  chunk_id uuid PRIMARY KEY,
  processing_generation_id uuid NOT NULL REFERENCES processing_generation(processing_generation_id) ON DELETE CASCADE,
  section_id uuid REFERENCES document_section(section_id),
  ordinal integer NOT NULL,
  chunk_kind text NOT NULL,
  text text NOT NULL,
  text_sha256 char(64) NOT NULL,
  token_count integer NOT NULL CHECK(token_count >= 0),
  page_start integer,
  page_end integer,
  char_start bigint NOT NULL,
  char_end bigint NOT NULL CHECK(char_end >= char_start),
  language text NOT NULL DEFAULT 'en',
  tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', coalesce(text,''))) STORED,
  UNIQUE(processing_generation_id, ordinal),
  UNIQUE(processing_generation_id, text_sha256, char_start, char_end)
);
CREATE INDEX ix_chunk_generation ON document_chunk(processing_generation_id, ordinal);
CREATE INDEX ix_chunk_tsv ON document_chunk USING gin(tsv);

CREATE TABLE bibliography_reference (
  reference_id uuid PRIMARY KEY,
  processing_generation_id uuid NOT NULL REFERENCES processing_generation(processing_generation_id) ON DELETE CASCADE,
  ordinal integer NOT NULL,
  raw_text text NOT NULL,
  raw_sha256 char(64) NOT NULL,
  parsed_title text,
  parsed_authors jsonb NOT NULL DEFAULT '[]'::jsonb,
  parsed_year integer,
  parsed_venue text,
  parsed_identifiers jsonb NOT NULL DEFAULT '{}'::jsonb,
  parser_confidence numeric(5,4) CHECK(parser_confidence BETWEEN 0 AND 1),
  resolution_status resolution_status NOT NULL DEFAULT 'UNRESOLVED',
  active_resolution_id uuid,
  UNIQUE(processing_generation_id, ordinal)
);
CREATE INDEX ix_reference_unresolved ON bibliography_reference(resolution_status) WHERE resolution_status IN ('UNRESOLVED','AMBIGUOUS');

CREATE TABLE citation_marker (
  citation_marker_id uuid PRIMARY KEY,
  processing_generation_id uuid NOT NULL REFERENCES processing_generation(processing_generation_id) ON DELETE CASCADE,
  reference_id uuid REFERENCES bibliography_reference(reference_id),
  marker_text text NOT NULL,
  section_id uuid REFERENCES document_section(section_id),
  page_number integer,
  char_start bigint,
  char_end bigint,
  sentence_text text,
  paragraph_text text,
  context_sha256 char(64),
  linkage_confidence numeric(5,4) CHECK(linkage_confidence BETWEEN 0 AND 1)
);
CREATE INDEX ix_marker_reference ON citation_marker(reference_id);

CREATE TABLE reference_resolution (
  reference_resolution_id uuid PRIMARY KEY,
  reference_id uuid NOT NULL REFERENCES bibliography_reference(reference_id),
  resolver_revision text NOT NULL,
  method text NOT NULL,
  candidate_paper_id uuid REFERENCES paper(paper_id),
  candidate_version_id uuid REFERENCES paper_version(paper_version_id),
  score numeric(8,6),
  evidence jsonb NOT NULL,
  decision resolution_status NOT NULL,
  active boolean NOT NULL DEFAULT false,
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX ux_resolution_active ON reference_resolution(reference_id) WHERE active;
ALTER TABLE bibliography_reference ADD CONSTRAINT fk_reference_active_resolution
  FOREIGN KEY(active_resolution_id) REFERENCES reference_resolution(reference_resolution_id) DEFERRABLE INITIALLY DEFERRED;

CREATE TABLE citation_edge (
  citation_edge_id uuid PRIMARY KEY,
  citing_paper_id uuid NOT NULL REFERENCES paper(paper_id),
  citing_version_id uuid NOT NULL REFERENCES paper_version(paper_version_id),
  reference_id uuid NOT NULL REFERENCES bibliography_reference(reference_id),
  cited_paper_id uuid NOT NULL REFERENCES paper(paper_id),
  cited_version_id uuid REFERENCES paper_version(paper_version_id),
  resolution_id uuid NOT NULL REFERENCES reference_resolution(reference_resolution_id),
  confidence numeric(5,4) NOT NULL CHECK(confidence BETWEEN 0 AND 1),
  confidence_tier confidence_tier NOT NULL,
  resolver_method text NOT NULL,
  active boolean NOT NULL DEFAULT true,
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE(citing_version_id, reference_id, cited_paper_id, resolution_id)
);
CREATE INDEX ix_citation_out ON citation_edge(citing_paper_id, confidence DESC) WHERE active;
CREATE INDEX ix_citation_in ON citation_edge(cited_paper_id, confidence DESC) WHERE active;

CREATE TABLE model_registry (
  model_id uuid PRIMARY KEY,
  purpose text NOT NULL,
  provider text NOT NULL,
  model_name text NOT NULL,
  revision text NOT NULL,
  artifact_sha256 char(64),
  dimension integer,
  max_tokens integer,
  license text,
  preprocessing_spec jsonb NOT NULL,
  preprocessing_hash char(64) NOT NULL,
  status text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE(purpose, provider, model_name, revision, preprocessing_hash)
);

CREATE TABLE embedding (
  embedding_id uuid PRIMARY KEY,
  entity_type text NOT NULL CHECK(entity_type IN ('PAPER_VERSION','CHUNK','CITATION_CONTEXT')),
  entity_id uuid NOT NULL,
  model_id uuid NOT NULL REFERENCES model_registry(model_id),
  vector vector(768), -- reference dimension; migration generated per selected model if different
  content_sha256 char(64) NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE(entity_type, entity_id, model_id)
);
-- Build CONCURRENTLY after loading enough rows; tune m/ef_construction empirically.
CREATE INDEX ix_embedding_hnsw_cosine ON embedding USING hnsw (vector vector_cosine_ops)
  WITH (m = 16, ef_construction = 128);

CREATE TABLE semantic_edge (
  semantic_edge_id uuid PRIMARY KEY,
  from_paper_id uuid NOT NULL REFERENCES paper(paper_id),
  to_paper_id uuid NOT NULL REFERENCES paper(paper_id),
  model_id uuid NOT NULL REFERENCES model_registry(model_id),
  snapshot_id uuid,
  similarity numeric(8,6) NOT NULL CHECK(similarity BETWEEN -1 AND 1),
  threshold numeric(8,6) NOT NULL,
  rank_from_source integer,
  build_id uuid,
  active boolean NOT NULL DEFAULT false,
  created_at timestamptz NOT NULL DEFAULT now(),
  CHECK(from_paper_id <> to_paper_id),
  UNIQUE(from_paper_id, to_paper_id, model_id, build_id)
);
CREATE INDEX ix_semantic_from ON semantic_edge(from_paper_id, similarity DESC) WHERE active;

CREATE TABLE corpus_selection_policy (
  policy_id uuid PRIMARY KEY,
  name text NOT NULL,
  source text NOT NULL CHECK(source='arxiv'),
  categories text[] NOT NULL,
  date_from date,
  date_to date,
  query text,
  max_records integer,
  policy_json jsonb NOT NULL,
  policy_hash char(64) NOT NULL UNIQUE,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE corpus_snapshot (
  snapshot_id uuid PRIMARY KEY,
  name text NOT NULL,
  policy_id uuid NOT NULL REFERENCES corpus_selection_policy(policy_id),
  status text NOT NULL CHECK(status IN ('DRAFT','MATERIALIZING','SEALED','FAILED','RETIRED')),
  readiness_policy_version text NOT NULL,
  manifest_sha256 char(64),
  counts jsonb NOT NULL DEFAULT '{}'::jsonb,
  sealed_at timestamptz,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE corpus_snapshot_member (
  snapshot_id uuid NOT NULL REFERENCES corpus_snapshot(snapshot_id) ON DELETE CASCADE,
  paper_id uuid NOT NULL REFERENCES paper(paper_id),
  paper_version_id uuid NOT NULL REFERENCES paper_version(paper_version_id),
  membership_status text NOT NULL CHECK(membership_status IN ('INCLUDED','PARTIAL','METADATA_ONLY','QUARANTINED','EXCLUDED')),
  reason_codes text[] NOT NULL DEFAULT '{}',
  PRIMARY KEY(snapshot_id, paper_id)
);
CREATE INDEX ix_snapshot_member_version ON corpus_snapshot_member(snapshot_id, paper_version_id);

CREATE TABLE index_build (
  index_build_id uuid PRIMARY KEY,
  snapshot_id uuid REFERENCES corpus_snapshot(snapshot_id),
  index_type text NOT NULL,
  model_id uuid REFERENCES model_registry(model_id),
  parameters jsonb NOT NULL,
  parameters_hash char(64) NOT NULL,
  item_count bigint,
  status build_status NOT NULL,
  artifact_id uuid REFERENCES artifact(artifact_id),
  projection_watermark bigint,
  validation_report jsonb NOT NULL DEFAULT '{}'::jsonb,
  started_at timestamptz,
  completed_at timestamptz,
  UNIQUE(snapshot_id, index_type, model_id, parameters_hash)
);

CREATE TABLE active_index (
  logical_name text PRIMARY KEY,
  index_build_id uuid NOT NULL REFERENCES index_build(index_build_id),
  activated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE job (
  job_id uuid PRIMARY KEY,
  job_type text NOT NULL,
  parent_job_id uuid REFERENCES job(job_id),
  idempotency_key text NOT NULL,
  status job_status NOT NULL,
  payload jsonb NOT NULL,
  result jsonb,
  error_code text,
  error_detail_redacted text,
  priority integer NOT NULL DEFAULT 0,
  attempt_count integer NOT NULL DEFAULT 0,
  max_attempts integer NOT NULL DEFAULT 5,
  next_run_at timestamptz,
  cancel_requested_at timestamptz,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE(job_type, idempotency_key)
);
CREATE INDEX ix_job_runnable ON job(status, next_run_at, priority DESC) WHERE status IN ('QUEUED','RETRY_WAIT');

CREATE TABLE job_attempt (
  job_attempt_id uuid PRIMARY KEY,
  job_id uuid NOT NULL REFERENCES job(job_id),
  attempt_number integer NOT NULL,
  worker_id text NOT NULL,
  lease_expires_at timestamptz,
  started_at timestamptz NOT NULL,
  heartbeat_at timestamptz,
  completed_at timestamptz,
  status job_status NOT NULL,
  error_code text,
  diagnostics jsonb NOT NULL DEFAULT '{}'::jsonb,
  UNIQUE(job_id, attempt_number)
);

CREATE TABLE outbox_event (
  outbox_event_id uuid PRIMARY KEY,
  aggregate_type text NOT NULL,
  aggregate_id uuid NOT NULL,
  aggregate_revision bigint NOT NULL,
  event_type text NOT NULL,
  schema_version integer NOT NULL,
  ordering_key text NOT NULL,
  payload jsonb NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  published_at timestamptz,
  delivery_attempts integer NOT NULL DEFAULT 0,
  last_error_redacted text,
  UNIQUE(aggregate_type, aggregate_id, aggregate_revision, event_type)
);
CREATE INDEX ix_outbox_pending ON outbox_event(created_at) WHERE published_at IS NULL;

CREATE TABLE projection_checkpoint (
  projection_name text PRIMARY KEY,
  last_event_id uuid,
  canonical_watermark bigint,
  updated_at timestamptz NOT NULL DEFAULT now(),
  health jsonb NOT NULL DEFAULT '{}'::jsonb
);

CREATE TABLE search_run (
  search_run_id uuid PRIMARY KEY,
  snapshot_id uuid NOT NULL REFERENCES corpus_snapshot(snapshot_id),
  query_hash char(64) NOT NULL,
  query_text_encrypted bytea,
  mode text NOT NULL,
  filters jsonb NOT NULL,
  configuration jsonb NOT NULL,
  configuration_hash char(64) NOT NULL,
  index_builds jsonb NOT NULL,
  projection_watermarks jsonb NOT NULL,
  stage_timings_ms jsonb NOT NULL,
  degraded_components text[] NOT NULL DEFAULT '{}',
  result_count integer NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE search_result (
  search_run_id uuid NOT NULL REFERENCES search_run(search_run_id) ON DELETE CASCADE,
  rank integer NOT NULL,
  paper_id uuid NOT NULL REFERENCES paper(paper_id),
  paper_version_id uuid NOT NULL REFERENCES paper_version(paper_version_id),
  final_score numeric(12,8) NOT NULL,
  score_components jsonb NOT NULL,
  matched_chunk_ids uuid[] NOT NULL DEFAULT '{}',
  graph_paths jsonb NOT NULL DEFAULT '[]'::jsonb,
  PRIMARY KEY(search_run_id, rank),
  UNIQUE(search_run_id, paper_id)
);

CREATE TABLE evidence_package (
  evidence_package_id uuid PRIMARY KEY,
  search_run_id uuid REFERENCES search_run(search_run_id),
  snapshot_id uuid NOT NULL REFERENCES corpus_snapshot(snapshot_id),
  manifest jsonb NOT NULL,
  manifest_sha256 char(64) NOT NULL UNIQUE,
  artifact_id uuid REFERENCES artifact(artifact_id),
  token_count integer NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE synthesis_run (
  synthesis_run_id uuid PRIMARY KEY,
  evidence_package_id uuid NOT NULL REFERENCES evidence_package(evidence_package_id),
  idempotency_key text NOT NULL UNIQUE,
  provider text NOT NULL,
  provider_profile text NOT NULL,
  prompt_version text NOT NULL,
  schema_version text NOT NULL,
  status synthesis_status NOT NULL,
  raw_response_artifact_id uuid REFERENCES artifact(artifact_id),
  answer_text text,
  caveats jsonb NOT NULL DEFAULT '[]'::jsonb,
  verification_summary jsonb NOT NULL DEFAULT '{}'::jsonb,
  error_code text,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE synthesis_claim (
  claim_id uuid PRIMARY KEY,
  synthesis_run_id uuid NOT NULL REFERENCES synthesis_run(synthesis_run_id) ON DELETE CASCADE,
  ordinal integer NOT NULL,
  claim_text text NOT NULL,
  material boolean NOT NULL DEFAULT true,
  support_status text NOT NULL CHECK(support_status IN ('PENDING','DIRECT','INDIRECT','CONFLICTING','UNSUPPORTED','REMOVED')),
  support_score numeric(6,5),
  UNIQUE(synthesis_run_id, ordinal)
);

CREATE TABLE claim_citation (
  claim_id uuid NOT NULL REFERENCES synthesis_claim(claim_id) ON DELETE CASCADE,
  evidence_source_id text NOT NULL,
  chunk_id uuid REFERENCES document_chunk(chunk_id),
  quote_start integer,
  quote_end integer,
  verifier_result jsonb NOT NULL DEFAULT '{}'::jsonb,
  PRIMARY KEY(claim_id, evidence_source_id, chunk_id)
);

CREATE TABLE evaluation_dataset (
  evaluation_dataset_id uuid PRIMARY KEY,
  name text NOT NULL,
  version text NOT NULL,
  task_type text NOT NULL,
  manifest_sha256 char(64) NOT NULL,
  artifact_id uuid REFERENCES artifact(artifact_id),
  license text,
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE(name, version, manifest_sha256)
);

CREATE TABLE evaluation_run (
  evaluation_run_id uuid PRIMARY KEY,
  evaluation_dataset_id uuid NOT NULL REFERENCES evaluation_dataset(evaluation_dataset_id),
  snapshot_id uuid REFERENCES corpus_snapshot(snapshot_id),
  run_kind text NOT NULL,
  status job_status NOT NULL,
  code_commit text NOT NULL,
  configuration jsonb NOT NULL,
  configuration_hash char(64) NOT NULL,
  model_manifest jsonb NOT NULL,
  hardware_manifest jsonb NOT NULL,
  seed bigint NOT NULL,
  report_artifact_id uuid REFERENCES artifact(artifact_id),
  started_at timestamptz,
  completed_at timestamptz,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE metric_observation (
  evaluation_run_id uuid NOT NULL REFERENCES evaluation_run(evaluation_run_id) ON DELETE CASCADE,
  metric_name text NOT NULL,
  slice_name text NOT NULL DEFAULT 'all',
  value double precision NOT NULL,
  ci_low double precision,
  ci_high double precision,
  sample_count integer,
  details jsonb NOT NULL DEFAULT '{}'::jsonb,
  PRIMARY KEY(evaluation_run_id, metric_name, slice_name)
);

CREATE TABLE audit_event (
  audit_event_id uuid PRIMARY KEY,
  actor_type text NOT NULL,
  actor_id text NOT NULL,
  action text NOT NULL,
  target_type text,
  target_id text,
  correlation_id text,
  details_redacted jsonb NOT NULL DEFAULT '{}'::jsonb,
  created_at timestamptz NOT NULL DEFAULT now()
);
