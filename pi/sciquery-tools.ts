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
  pi.registerTool({
    name: "search_paper",
    label: "Search Paper",
    description:
      "Search a paper for short passages, each returned with a citable [S#] the reader can click. Use it to anchor a claim in a citation, or to locate material when only the section outline was provided.",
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
    name: "read_section",
    label: "Read Section",
    description:
      "Read one section of a paper in full, by the section_index shown in its header or outline (or by section_name). Use it for a section that was not inlined — the references, or anything the outline only names. An out-of-range index comes back with the paper's section list.",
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
          { type: "text" as const, text: `Page ${result.page} of ${result.page_count}` },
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
