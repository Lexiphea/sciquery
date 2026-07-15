# Dependency and model management

## Third-party software classes

- core libraries/frameworks;
- infrastructure services/images;
- scholarly parsers;
- model/tokenizer artifacts;
- volatile adapters (`pi-acp`, ACP SDK/schema);
- evaluation datasets/tools.

Each class records source, version/revision, license, checksum/digest, purpose, update policy, and known security/compatibility notes.

## Volatile ACP/Pi policy

Pin the installed Pi and `pi-acp` versions in a local compatibility manifest generated after a successful smoke test. Pin the ACP schema/SDK used for golden messages. Do not use `npx ... latest` in the final capstone environment. Upgrade one component at a time and rerun initialize/session/prompt/update/permission/cancel tests.

## Models

Use immutable repository revisions when available, verify expected files/hashes, review license/model card, cache in a controlled path, and prohibit silent online model replacement during final runs. Model download is a setup step, not application request behavior.

## Vulnerability handling

Critical exploitable issues block release. High issues require fix or written time-bounded waiver with exposure analysis. Model files are treated as data and loaded with safe serialization settings where supported; avoid arbitrary-code trust flags unless reviewed and isolated.
