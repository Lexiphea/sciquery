# Personas and jobs to be done

## P1 — Capstone researcher/operator

**Context:** installs and operates SciQuery, chooses a topic corpus, runs experiments, and produces the capstone evidence.  
**Goals:** reproducible ingestion; transparent failures; stable benchmark reports; manageable local hardware use.  
**Failure sensitivities:** silent corpus drift, untraceable model changes, unrecoverable queues, misleading metrics, license violations.

Jobs:

- Define an arXiv corpus selection policy and materialize a snapshot.
- Observe each paper's processing state and retry or quarantine failures.
- Compare retrieval configurations from a single benchmark command.
- Export tables and plots for an academic report.
- Demonstrate graph contribution through ablation rather than anecdote.
- Keep personal agent credentials local and out of logs, repositories, and containers not requiring them.

## P2 — Research search user

**Context:** explores a CS/ML/AI topic and may not know exact terminology.  
**Goals:** retrieve relevant papers quickly, understand why they ranked, follow citations, and request a cited overview.  
**Failure sensitivities:** fabricated sources, duplicate versions, irrelevant graph expansion, opaque scores, stale or incomplete indexing.

Jobs:

- Search using a natural-language research question.
- Filter by category, year, version date, and availability.
- Inspect title, abstract, authors, arXiv link, score breakdown, matching passages, and citation neighbors.
- Toggle graph expansion to understand its effect.
- Request a synthesis with scope and evidence limits made explicit.
- Open the cited arXiv source rather than download a re-hosted PDF.

## P3 — Evaluator/supervisor

**Context:** audits the implementation and research claims.  
**Goals:** trace proposal requirements, reproduce experiments, inspect limitations, and verify that conclusions follow from evidence.  
**Failure sensitivities:** cherry-picked queries, non-reproducible metrics, hidden exclusions, target leakage, unreported failed papers.

Jobs:

- Navigate requirement-to-test traceability.
- Review corpus inclusion/exclusion and parser failure distributions.
- Re-run a benchmark from a frozen configuration.
- Inspect confidence intervals and per-query deltas.
- Verify a sample of claim-to-source mappings.
- Distinguish achieved results from aspirational targets.

## Anti-personas

- Anonymous public users invoking the personal Pi/ChatGPT agent gateway.
- Organizations requiring production tenancy, regulatory controls, or uptime guarantees.
- Users expecting legal access to publisher-controlled full text.
- Users treating generated synthesis as a citable primary source.
