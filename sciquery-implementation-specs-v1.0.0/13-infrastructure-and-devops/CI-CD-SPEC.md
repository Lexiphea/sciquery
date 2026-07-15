# CI/CD specification

## Pull-request pipeline

1. validate generated/spec manifests and no unintended binary/large file;
2. Python formatting/lint/type/architecture checks;
3. unit and contract tests with deterministic adapters;
4. OpenAPI and JSON Schema validation;
5. SQL migration syntax/schema smoke against PostgreSQL/pgvector service;
6. Node gateway format/type/unit/golden ACP transport tests;
7. core Compose smoke with fake model/provider where runner permits;
8. dependency, secret, license, and container vulnerability scans;
9. build images and produce SBOM/provenance metadata.

No network corpus harvest or live ChatGPT/Pi authentication occurs in CI.

## Main/release pipeline

- build immutable images tagged by commit and digest;
- run integration tests;
- publish artifacts to private/local registry if used;
- generate release manifest and checksums;
- require manual approval for schema migration and capstone deployment;
- run smoke tests and rollback on failure.

## Locking

Python uses a generated lock (for example `uv.lock`) from `pyproject.toml`. Node uses `package-lock.json`/equivalent. Final evaluation records lock hashes. Renovation/upgrades happen in dedicated changes with compatibility tests; `latest` is not used in final manifests.

## Branch/release policy

Protected main, reviewed changes, conventional commits optional, semantic version tags, changelog, ADR updates for material architecture changes. Final capstone experiment configurations live under version control and are immutable after report acceptance.
