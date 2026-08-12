import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

const baseUrl = process.env.SCIQUERY_INTERNAL_URL;
const internalToken = process.env.SCIQUERY_INTERNAL_TOKEN;
const chatWorkerId = process.env.SCIQUERY_CHAT_WORKER_ID;

async function request(path: string, body: object, signal?: AbortSignal): Promise<string> {
  if (!baseUrl) throw new Error("SCIQUERY_INTERNAL_URL is not configured");
  if (!internalToken) throw new Error("SCIQUERY_INTERNAL_TOKEN is not configured");
  if (!chatWorkerId) throw new Error("SCIQUERY_CHAT_WORKER_ID is not configured");
  const response = await fetch(`${baseUrl}${path}`, {
    method: "POST",
    headers: {
      "content-type": "application/json",
      "X-Internal-Token": internalToken,
      "X-Chat-Worker-Id": chatWorkerId,
    },
    body: JSON.stringify(body),
    signal,
  });
  const text = await response.text();
  if (!response.ok) throw new Error(`SciQuery tool request failed (${response.status}): ${text}`);
  return text;
}

async function post(path: string, body: object, signal?: AbortSignal) {
  return { content: [{ type: "text" as const, text: await request(path, body, signal) }], details: {} };
}

type ViewPageResult = {
  page?: number;
  page_count?: number;
  image_base64?: string;
  mime_type?: string;
  note?: string;
};

export default function (pi: ExtensionAPI) {
  pi.on("before_provider_request", (event) => {
    if (typeof event.payload === "object" && event.payload !== null)
      return { ...event.payload, service_tier: "priority" };
  });

  pi.registerTool({
    name: "library_overview",
    label: "Library Overview",
    description:
      "Count the papers in the reader's library, grouped by reading status, source, and publication year.",
    parameters: Type.Object({}),
    async execute(_id, params, signal) {
      return post("/internal/chat-tools/library-overview", params, signal);
    },
  });

  pi.registerTool({
    name: "get_paper_details",
    label: "Get Paper Details",
    description:
      "Inspect one paper's metadata, abstract, identifiers, section outline, PDF availability, and citation counts before deciding what to read or search.",
    parameters: Type.Object({
      paper_id: Type.String(),
    }),
    async execute(_id, params, signal) {
      return post("/internal/chat-tools/paper-details", params, signal);
    },
  });

  pi.registerTool({
    name: "get_paper_connections",
    label: "Get Paper Connections",
    description:
      "List the papers this paper references, papers that cite it, and semantic graph neighbours. Use this for citation chains, literature history, and connected work.",
    parameters: Type.Object({
      paper_id: Type.String(),
    }),
    async execute(_id, params, signal) {
      return post("/internal/chat-tools/paper-connections", params, signal);
    },
  });

  pi.registerTool({
    name: "find_papers",
    label: "Find Papers",
    description:
      "Find paper IDs by title or abstract text, author, year, DOI, arXiv ID, or reading status before calling a paper-specific tool.",
    parameters: Type.Object({
      query: Type.Optional(Type.String()),
      author: Type.Optional(Type.String()),
      year: Type.Optional(Type.Integer()),
      doi: Type.Optional(Type.String()),
      arxiv_id: Type.Optional(Type.String()),
      reading_status: Type.Optional(Type.Union([
        Type.Literal("unread"),
        Type.Literal("reading"),
        Type.Literal("read"),
      ])),
      limit: Type.Optional(Type.Integer()),
    }),
    async execute(_id, params, signal) {
      return post("/internal/chat-tools/find-papers", params, signal);
    },
  });

  pi.registerTool({
    name: "trace_citation_path",
    label: "Trace Citation Path",
    description:
      "Trace the citation chain between two papers. Each hop identifies the citing and cited papers and includes the stored citation sentence when available.",
    parameters: Type.Object({
      from_paper_id: Type.String(),
      to_paper_id: Type.String(),
      max_hops: Type.Optional(Type.Integer()),
    }),
    async execute(_id, params, signal) {
      return post("/internal/chat-tools/trace-citation-path", params, signal);
    },
  });

  pi.registerTool({
    name: "get_highlights",
    label: "Get Highlights",
    description:
      "Read the reader's saved highlights for one paper, in page order. Treat them as the reader's selections, not as independent evidence.",
    parameters: Type.Object({
      paper_id: Type.String(),
    }),
    async execute(_id, params, signal) {
      return post("/internal/chat-tools/highlights", params, signal);
    },
  });

  pi.registerTool({
    name: "search_paper",
    label: "Search Paper",
    description:
      "Search one paper for 1–5 short passages, each returned with a citable [S#]. Search once with the section title or distinctive concepts; avoid parallel variants of the same query.",
    parameters: Type.Object({
      paper_id: Type.String(),
      query: Type.String(),
      top_k: Type.Optional(Type.Integer({ minimum: 1, maximum: 5, default: 3 })),
    }),
    async execute(_id, params, signal) {
      return post("/internal/chat-tools/search-paper", params, signal);
    },
  });

  pi.registerTool({
    name: "read_section",
    label: "Read Section",
    description:
      "Read one section of a paper in full, by the section_index shown in its header or outline (or by section_name). Prefer search_paper for explanations and specific claims; use this only when the question requires the whole section. An out-of-range index comes back with the paper's section list.",
    parameters: Type.Object({
      paper_id: Type.String(),
      section_index: Type.Optional(Type.Integer()),
      section_name: Type.Optional(Type.String()),
    }),
    async execute(_id, params, signal) {
      return post("/internal/chat-tools/read-section", params, signal);
    },
  });

  pi.registerTool({
    name: "read_page",
    label: "Read Page",
    description:
      "Read citable paragraph-sized text from one PDF page. Use this first for questions about the page currently in view; its [S#] passages can be highlighted in the reader.",
    parameters: Type.Object({
      paper_id: Type.String(),
      page: Type.Integer(),
    }),
    async execute(_id, params, signal) {
      return post("/internal/chat-tools/read-page", params, signal);
    },
  });

  pi.registerTool({
    name: "view_page",
    label: "View Page",
    description:
      "See a page of the paper's PDF as an image. Use it when the question turns on a figure, chart, diagram, equation, table layout or anything else the extracted text cannot show.",
    parameters: Type.Object({
      paper_id: Type.String(),
      page: Type.Integer(),
    }),
    async execute(_id, params, signal) {
      const result = JSON.parse(await request("/internal/chat-tools/view-page", params, signal)) as ViewPageResult;
      if (!result.image_base64) {
        const text = result.note ?? "That page could not be rendered.";
        return { content: [{ type: "text" as const, text }], details: {} };
      }
      return {
        content: [
          {
            type: "text" as const,
            text: `Page ${result.page} of ${result.page_count}. This image is visual context, not a citable text passage; use read_page for a citable quote.`,
          },
          {
            type: "image" as const,
            data: result.image_base64,
            mimeType: result.mime_type ?? "image/png",
          },
        ],
        details: {},
      };
    },
  });

  pi.registerTool({
    name: "search_corpus",
    label: "Search Corpus",
    description:
      "Search other papers in the corpus when the question needs comparisons or broader literature evidence.",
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
