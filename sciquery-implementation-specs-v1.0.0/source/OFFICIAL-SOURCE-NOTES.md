# Official source notes

This file separates proposal-derived requirements from current integration facts.

## Pi and ACP

The selected local demonstration integration uses Pi as the user-configured agent and `pi-acp` as an ACP-to-Pi RPC bridge. Pi's upstream documentation describes installation as a Node package, interactive `/login`, support for subscription-based providers including ChatGPT/Codex, and programmatic RPC/SDK modes. The adapter documentation requires a separately installed/configured Pi and warns that its early versions may have breaking changes. ACP itself is the versioned protocol boundary between editor/client and agent.

**Engineering consequence:** isolate this dependency behind a private gateway, pin exact versions after a successful compatibility suite, preserve protocol fixtures, and keep fake mode as the deterministic default.

## ChatGPT/Codex entitlement boundary

OpenAI's official Codex authentication documentation distinguishes ChatGPT subscription sign-in from API-key usage. It also directs programmatic CI/CD automation toward API keys and warns against exposing Codex in untrusted environments. SciQuery therefore allows subscription sign-in only for a trusted local, single-user capstone demonstration. It does not treat a personal subscription as a production service credential.

## arXiv boundary

arXiv's API terms require clients to make no more than one request every three seconds and to use a single connection. Metadata is broadly reusable, but submitted content remains subject to its authors' license/copyright. Private research processing is supported; third-party services must not redistribute PDFs without permission and should link users back to arXiv.

**Engineering consequence:** one globally serialized arXiv source adapter, explicit user agent/contact, cache/checkpoints, no public PDF endpoint, private object bucket, source links in search results, and reproducible corpus manifests containing identifiers rather than redistributed full text.
