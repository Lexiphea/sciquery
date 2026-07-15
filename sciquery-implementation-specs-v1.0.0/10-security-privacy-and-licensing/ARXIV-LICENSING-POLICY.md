# arXiv licensing and content policy

## Policy basis

arXiv descriptive metadata may be used for discovery. E-prints remain subject to applicable copyright and license terms. The system therefore distinguishes private research processing from redistribution.

## Allowed first-release behavior

- retrieve/store/transform metadata;
- privately acquire and process PDFs for research;
- build search, citation graph, embeddings, and evaluation artifacts;
- display descriptive metadata and limited evidence snippets required for search/review, subject to project policy;
- direct users to the arXiv abstract page and source PDF;
- record the source-provided license URI/code where available.

## Prohibited default behavior

- serving stored arXiv PDFs or source packages from SciQuery;
- packaging corpus PDFs in exports, backups intended for sharing, or this specification archive;
- assuming “on arXiv” means Creative Commons redistribution;
- bypassing throttles, access mechanisms, robots controls, or source availability;
- representing SciQuery as endorsed by arXiv.

## License-aware fields

Each version/artifact stores source license URI, acquisition purpose, retention class, `redistribution_permitted` tri-state (`true`, `false`, `unknown`), decision basis, and decision timestamp/policy version. Unknown defaults to no redistribution.

## UI/API behavior

- source links prefer abstract page, with external PDF link clearly identified;
- no `/papers/{id}/pdf` application route exists;
- exports include metadata/source links and derived metrics, not source PDFs/full text;
- evidence snippets are bounded and used for research verification rather than full-text replacement;
- deletion/retention controls can remove source PDFs while retaining metadata and hashes.

## Corpus sharing

A reproducible corpus is shared as a manifest of arXiv IDs/versions, metadata hashes, selection policy, and processing configuration. Recipients reacquire content under their own compliant source access and rights assessment.
