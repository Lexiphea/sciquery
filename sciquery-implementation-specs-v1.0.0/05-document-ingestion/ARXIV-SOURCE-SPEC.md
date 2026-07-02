# arXiv source adapter specification

## Source strategy

The first release uses arXiv only. Metadata acquisition has two modes:

- **OAI-PMH incremental harvest:** preferred for date/category-oriented corpus construction and periodic metadata updates.
- **Atom API targeted discovery:** used for operator queries, specific identifiers, bootstrap samples, and low-volume validation.

The adapter stores raw responses before normalization. It identifies itself using a descriptive user agent and operator contact. All legacy arXiv interfaces share a process-wide limiter: one connection and no more than one request every three seconds. Retries increase delay; they never parallelize around the limit.

## Selection policy

A corpus policy contains:

- included arXiv categories, initially a reviewed subset such as `cs.AI`, `cs.CL`, `cs.CV`, `cs.IR`, `cs.LG`, `cs.NE`, `cs.RO`, and `stat.ML`;
- date interval based on submitted or updated date;
- optional query expression;
- maximum metadata records and maximum PDFs;
- language policy (`en` heuristic/metadata where available);
- version policy (`latest` for active search plus all observed version metadata);
- withdrawal and replacement handling;
- private-PDF retention profile;
- readiness threshold.

The final policy must be frozen and hashed. Category choice is part of research scope and must not be silently expanded.

## Identifier parsing

Support modern IDs (`YYMM.number`) and legacy IDs (`archive/YYMMnumber`), each optionally suffixed with `vN`. Normalization preserves case only where legacy semantics require it, validates version >=1, and separates base/source-version keys.

## Metadata mapping

| arXiv field | Canonical destination |
|---|---|
| id | base ID + versioned ID, abstract link |
| title | version title + normalized title |
| summary | abstract |
| authors | ordered source names; optional affiliations |
| category/primary_category | version categories |
| submitted/updated | version timestamps |
| comment | comments |
| journal_ref | journal reference |
| doi | external identifier |
| license | source license URI/code |
| links | abstract/PDF/source links with rel/type |

Normalization collapses whitespace but retains raw metadata. LaTeX-like title text is preserved and separately normalized for matching.

## Incremental checkpoints

A checkpoint records adapter mode, set/category, from/until date, resumption token or API offset, last successful request hash, last source timestamp, and completion. A failed page is retried with the same cursor. The adapter must not advance the cursor until all records in the page are durably upserted.

## PDF acquisition policy

PDFs are downloaded only for private research processing. The application records license metadata but does not assume that every PDF is redistributable. It validates redirect host, content type/signature, size, page count, encryption, and content hash. The UI returns arXiv links, never application PDF URLs.

## Backoff

- minimum normal interval: 3 seconds plus small jitter;
- transient 429/5xx/network: exponential backoff beginning above the normal interval, capped at 15 minutes;
- `Retry-After`: respected when greater;
- maximum request attempts: 5 by default;
- circuit opens after configured rolling failure threshold;
- a source job preserves its cursor and becomes `RETRY_WAIT` rather than spawning replacements.
