# Release and rollback

## Release contents

- code/image digests;
- database migration set and schema version;
- dependency locks/SBOM;
- model/parser/prompt/schema/index compatibility manifest;
- redacted configuration template and fingerprint;
- backup and restore evidence;
- test/security/evaluation summary;
- known issues and deferred requirements;
- rollback instructions.

## Deployment

1. preflight disk/backup/health;
2. stop/pause state-changing jobs if migration requires it;
3. apply backward-compatible migration;
4. deploy API/workers with old projections still active;
5. run fixture smoke and reconciliation;
6. build new projections/indexes if required;
7. atomically activate validated builds;
8. enable agent gateway last and run bounded smoke;
9. monitor rollback window.

## Rollback

Application rollback is allowed while schema remains compatible. Index/projection rollback switches active pointers/aliases. A destructive schema rollback is avoided; restore backup only under documented incident conditions. Model/prompt rollback creates a new active configuration and does not rewrite historical runs.
