import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

const baseUrl = process.env.SCIQUERY_INTERNAL_URL;
const internalToken = process.env.SCIQUERY_INTERNAL_TOKEN;

async function post(path: string, body: object, signal?: AbortSignal) {
  if (!baseUrl) throw new Error("SCIQUERY_INTERNAL_URL is not configured");
  if (!internalToken) throw new Error("SCIQUERY_INTERNAL_TOKEN is not configured");
  const response = await fetch(`${baseUrl}${path}`, {
    method: "POST",
    headers: { "content-type": "application/json", "X-Internal-Token": internalToken },
    body: JSON.stringify(body),
    signal,
  });
  const text = await response.text();
  if (!response.ok) throw new Error(`SciQuery tool request failed (${response.status}): ${text}`);
  return { content: [{ type: "text" as const, text }], details: {} };
}

export default function (pi: ExtensionAPI) {
  pi.registerTool({
    name: "search_paper",
    label: "Search Paper",
    description: "Search passages in the focused paper when its abstract or preloaded excerpts are insufficient.",
    parameters: Type.Object({
      paper_id: Type.String(),
      query: Type.String(),
      top_k: Type.Optional(Type.Number()),
    }),
    async execute(_id, params, signal) {
      return post("/internal/chat-tools/search-paper", params, signal);
    },
  });

  pi.registerTool({
    name: "search_corpus",
    label: "Search Corpus",
    description: "Search other papers in the corpus when the question needs comparisons or broader literature evidence.",
    parameters: Type.Object({
      query: Type.String(),
      top_k: Type.Optional(Type.Number()),
    }),
    async execute(_id, params, signal) {
      return post("/internal/chat-tools/search-corpus", params, signal);
    },
  });

  pi.registerTool({
    name: "similar_papers",
    label: "Similar Papers",
    description: "Find semantically related, citing, and cited papers when asked for similar or related work.",
    parameters: Type.Object({
      paper_id: Type.String(),
    }),
    async execute(_id, params, signal) {
      return post("/internal/chat-tools/similar-papers", params, signal);
    },
  });

  pi.registerTool({
    name: "search_my_notes",
    label: "Search My Notes",
    description:
      "Search the reader's own notes on the papers they have read. Their thinking, not the literature — never a substitute for evidence from a paper.",
    parameters: Type.Object({
      query: Type.String(),
      top_k: Type.Optional(Type.Number()),
    }),
    async execute(_id, params, signal) {
      return post("/internal/chat-tools/search-notes", params, signal);
    },
  });
}
