// Defensive parsers for JSON the API hands back. Nothing here trusts a shape:
// a field that is not what it claims to be is dropped, not coerced.

import type { PaperSummary } from "./types.js";

export function record(value: unknown): Record<string, unknown> | null {
  return value !== null && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

export function parsePaper(value: unknown): PaperSummary | null {
  const item = record(value);
  if (!item || typeof item.paper_id !== "string") return null;
  return {
    paper_id: item.paper_id,
    title: typeof item.title === "string" ? item.title : item.paper_id,
    authors: Array.isArray(item.authors) && item.authors.every((v) => typeof v === "string") ? item.authors : null,
    year: typeof item.year === "number" ? item.year : null,
    venue: typeof item.venue === "string" ? item.venue : null,
    source: typeof item.source === "string" ? item.source : null,
    doi: typeof item.doi === "string" ? item.doi : null,
    arxiv_id: typeof item.arxiv_id === "string" ? item.arxiv_id : null,
  };
}

export function parsePapers(value: unknown): PaperSummary[] {
  return Array.isArray(value) ? value.map(parsePaper).filter((p): p is PaperSummary => p !== null) : [];
}
