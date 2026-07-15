# Release checklist

## Build and configuration

- [ ] code commit tagged; working tree clean;
- [ ] Python/Node locks and container digests recorded;
- [ ] schema migration status clean; backup taken;
- [ ] parser/model/prompt/schema/index revisions recorded;
- [ ] redacted configuration validates; no unsafe production/subscription combination;
- [ ] manifest/checksums generated.

## Correctness and evaluation

- [ ] mandatory tests pass;
- [ ] corpus snapshot sealed and counts reconciled;
- [ ] primary retrieval matrix and ablations complete;
- [ ] citation extraction/resolution results complete;
- [ ] synthesis audit/verification results complete or limitation explicitly accepted;
- [ ] performance/load/resource report complete;
- [ ] hypotheses labeled supported/not supported/inconclusive.

## Security, rights, operations

- [ ] secret/dependency/container scans reviewed;
- [ ] Pi auth/session files absent from repository/archive;
- [ ] restricted source PDFs absent from shareable artifacts;
- [ ] arXiv throttle/non-serving tests pass;
- [ ] prompt-injection/permission-denial tests pass;
- [ ] backup/restore and projection rebuild exercised;
- [ ] alerts/runbooks and demo fallback verified;
- [ ] UI accessibility/source-link checks complete.

## Documentation

- [ ] requirement traceability complete;
- [ ] ADR/risk/deviation log current;
- [ ] operator and reproduction instructions tested by a clean environment where practical;
- [ ] known issues and limitations prominent;
- [ ] final capstone report references immutable run manifests.
