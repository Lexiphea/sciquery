# Synthesis architecture

## Boundary

Synthesis is an optional downstream consumer of search evidence. It never controls corpus membership, citation resolution, or ranking truth. The provider receives a bounded evidence package and returns a proposed structured answer. SciQuery remains responsible for schema validation, source-ID validation, claim verification, status, and publication.

## `SynthesisProvider` port

```python
class SynthesisProvider(Protocol):
    async def health(self) -> ProviderHealth: ...
    async def generate(
        self,
        request: ProviderRequest,
        *,
        timeout_seconds: float,
        cancellation: CancellationToken,
    ) -> ProviderResponse: ...
```

`ProviderRequest` contains prompt version, schema version, system instruction, user question, evidence records, output token limit, temperature policy, and correlation ID. It never contains object-store credentials, database credentials, arbitrary filesystem paths, or raw user secrets.

## Adapters

- `FakeSynthesisProvider`: deterministic CI and contract testing.
- `PiAcpSynthesisProvider`: calls the local Node agent gateway. Selected for the capstone demonstration.
- `OpenAIPlatformProvider`: future/optional usage-based API adapter; separate billing and credentials.
- `LocalModelProvider`: future local inference adapter if a suitable generative model is hosted.

## Evidence package

An evidence package is immutable and includes:

- normalized question and optional synthesis intent;
- snapshot/search/configuration IDs;
- ordered sources with stable `S1`, `S2`, … IDs;
- arXiv ID/version, title, authors, year, source links;
- selected chunks with stable `S1-C1` span IDs, section/page/offset, content hash, and exact text;
- citation paths/context IDs used for graph-informed evidence;
- coverage and truncation decisions;
- total token estimate and package hash.

## Context selection

Use a two-level budget:

1. source budget ensures paper diversity and prevents one paper from consuming all context;
2. span budget selects top evidence chunks using passage relevance, section diversity, and result rank.

Default starting limits: 10 sources, 3 spans/source, 12,000 evidence tokens, 1,500 output tokens. These are provider/model dependent and must be configured below actual context limits.

## Publication rule

The provider response is never returned directly as `verified`. It passes parsing, source/span ID validation, claim normalization, evidence checks, and policy. A raw provider answer may be retained as a restricted artifact for debugging but is not the user-facing final result.
