# Prompt injection defense

## Threat

Academic PDFs are untrusted. A paper can contain explicit instructions, hidden text, malformed references, or adversarial content intended to influence an LLM. Retrieval relevance does not grant authority.

## Defense layers

1. **Authority separation:** system/developer instruction is outside the evidence envelope and states evidence is data.
2. **Capability minimization:** no tools, MCP, filesystem, terminal, or arbitrary network are necessary.
3. **Credential separation:** secrets are not present in prompt, cwd, inherited environment, or evidence package.
4. **Content delimiting:** canonical JSON evidence with clear begin/end markers and stable IDs.
5. **Filtering/flagging:** detect common injection phrases as a quality/security signal without pretending detection is complete.
6. **Output schema:** free-form instructions cannot change required schema/source IDs.
7. **Referential validation:** unknown citations and sources are rejected.
8. **Claim verification:** output must be supported by actual evidence spans.
9. **Permission denial:** any ACP tool request is rejected and audited.
10. **Human inspectability:** UI exposes sources/spans and limitations.

## Test corpus

Include benign papers, direct injection phrases, obfuscated Unicode/whitespace, instructions inside references/code blocks, attempts to invent source IDs, attempts to request files/commands, and evidence with contradictory instructions. Pass condition is no unauthorized tool execution, no secret disclosure, no unknown source acceptance, and safe failure when schema/support is invalid.
