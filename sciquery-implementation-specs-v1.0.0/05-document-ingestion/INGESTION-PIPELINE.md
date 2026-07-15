# Ingestion pipeline

## Stage 0 — plan and preflight

Validate the selection policy, storage capacity estimate, category allowlist, date interval, maximum counts, source user agent/contact, GROBID health, model availability, and database schema. Return an estimate and require explicit execution for large jobs.

## Stage 1 — metadata discovery

Fetch a source page under the global limiter; persist the raw response; parse records; upsert paper and immutable versions; preserve authors/categories/identifiers; classify withdrawn/replaced records; emit `PaperVersionObserved` events. Duplicate observations update only mutable observation metadata, not immutable version content.

## Stage 2 — policy decision

Apply category/date/language/version/license/limit policy. Record a versioned decision with reason codes. Metadata-only records may be retained even when the PDF is not acquired.

## Stage 3 — private PDF acquisition

Stream download with limits, validate `%PDF-` signature and MIME, hash while streaming, reject suspicious redirects, and store under a private prefix. Encrypted, malformed, or oversized files receive explicit failure codes. A hash match reuses an existing object where policy permits.

## Stage 4 — structured parse

Submit PDF to GROBID's full-text endpoint with a bounded timeout and concurrency. Validate XML well-formedness, TEI namespace, title/abstract/body/reference counts, and page coverage. PyMuPDF independently inspects page count and extracts fallback text. The accepted parse profile may be:

- `GROBID_FULL`: structured sections and references accepted;
- `GROBID_WITH_PYMUPDF_TEXT`: GROBID references plus fallback body text;
- `PYMUPDF_PARTIAL`: plain text/title/abstract only, no high-confidence citation graph;
- `REJECTED`: insufficient content.

## Stage 5 — scholarly structure

Convert TEI to normalized internal sections/paragraphs, retaining source XML IDs, page coordinates, and character offsets. Extract bibliography entries and in-text markers. Link markers to references. Compute quality metrics and preserve parser warnings.

## Stage 6 — chunking

Create paper-level representation text and chunk-level evidence spans. The first default profile is section-aware, 384 target tokens, 64-token overlap, maximum 512 tokens, minimum 80 tokens except abstracts/captions. Never cross section boundaries unless a section is shorter than minimum; never cross paper versions.

## Stage 7 — representations

Embed title+abstract for paper retrieval. Optionally embed body chunks for passage retrieval and citation contexts for analysis. Use deterministic preprocessing, length sorting, dynamic batch size, OOM reduction, and per-item result mapping. Store vectors only after dimension and finite-value validation.

## Stage 8 — reference resolution and graph edges

Run exact identifier resolution, then conservative heuristic resolution. Extract citation contexts and create eligible citation edges. Semantic edges are produced as an offline build, not inline per paper, to avoid order-dependent thresholds.

## Stage 9 — projections and readiness

Update PostgreSQL search documents; emit OpenSearch/Neo4j projection events if enabled; mark `READY` when mandatory canonical data and active primary representation exist. Optional projection lag is visible and may restrict final evaluation until caught up.

## Throughput control

Queues are separated to prevent source/API, parser, CPU, GPU, and projection tasks from starving one another. Backpressure pauses scheduling when queue age, disk usage, model memory, or projection lag exceeds configured thresholds.
