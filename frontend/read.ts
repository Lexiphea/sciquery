import pdfWorkerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import type { JsonValue, PaperSummary, UploadResult } from "./types.js";

// Read — the flagship view. Library sidebar, PDF.js viewer with a text
// layer, and a per-paper streaming chat whose worklog narrates every tool
// call. Citation chips are green when they jump inside the focused PDF and
// blue when they point at another corpus paper.

interface Citation {
  marker?: string;
  source_id?: string;
  chunk_id?: string;
  paper_id?: string;
  page_start?: number;
  page_end?: number;
  section?: string;
  quote?: string;
  text?: string;
  snippet?: string;
}
interface CorpusItem extends PaperSummary {
  score?: number;
}
interface StoredStep {
  type: "tool_start" | "tool_result" | string;
  tool?: string;
  query?: string;
  summary?: string;
}
interface StoredMessage {
  role: "user" | "assistant";
  text: string;
  sources?: Citation[];
  steps_summary?: StoredStep[];
}
interface ChatMessage {
  role: "user" | "assistant";
  content: string;
}
interface Conversation {
  id: string;
  paper_id: string;
  title: string | null;
  updated_at: string;
}
interface ChatState {
  messages: ChatMessage[];
  dom: HTMLDivElement;
  streaming: boolean;
  controller: AbortController | null;
  conversationId: string | null;
  conversations: Conversation[];
  hydrated: boolean;
  hydration: Promise<void> | null;
}
interface ChatTurn extends HTMLDivElement {
  __conv?: string | null;
  __msg?: string;
  __retried?: boolean;
}
interface PageWrapper extends HTMLDivElement {
  __page: number;
  __rendered: boolean;
  __seq: number;
}
interface PdfViewport {
  width: number;
  height: number;
  scale: number;
  convertToViewportRectangle(rect: number[]): number[];
  convertToViewportPoint(x: number, y: number): number[];
}
interface PdfRenderTask {
  promise: Promise<void>;
  cancel(): void;
}
interface PdfPage {
  getViewport(options: { scale: number }): PdfViewport;
  render(options: {
    canvasContext: CanvasRenderingContext2D;
    viewport: PdfViewport;
    transform: number[] | null;
  }): PdfRenderTask;
  streamTextContent(): unknown;
  getAnnotations(): Promise<unknown[]>;
}
interface PdfDocument {
  numPages: number;
  getPage(page: number): Promise<PdfPage>;
  getDestination(id: string): Promise<unknown[] | null>;
  getPageIndex(ref: unknown): Promise<number>;
  destroy(): Promise<void>;
}
interface PdfJsModule {
  GlobalWorkerOptions: { workerSrc: string };
  getDocument(options: { url: string }): { promise: Promise<PdfDocument> };
  TextLayer: new (options: {
    textContentSource: unknown;
    container: HTMLDivElement;
    viewport: PdfViewport;
  }) => { render(): Promise<void> };
}
interface SseData {
  stage?: string;
  message?: string;
  tool?: string;
  query?: string;
  summary?: string;
  text?: string;
  items?: Array<Citation | CorpusItem>;
  citations?: Citation[];
  sources?: Citation[];
}
type LibrarySort = "added" | "title" | "published";
type SortDirection = "asc" | "desc";

function record(value: unknown): Record<string, unknown> | null {
  return value !== null && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}
function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
function parsePaper(value: unknown): PaperSummary | null {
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
function parsePapers(value: unknown): PaperSummary[] {
  return Array.isArray(value) ? value.map(parsePaper).filter((p): p is PaperSummary => p !== null) : [];
}
function parseConversation(value: unknown): Conversation | null {
  const item = record(value);
  return item && typeof item.id === "string" && typeof item.paper_id === "string"
    ? {
        id: item.id,
        paper_id: item.paper_id,
        title: typeof item.title === "string" ? item.title : null,
        updated_at: typeof item.updated_at === "string" ? item.updated_at : "",
      }
    : null;
}
function parseConversations(value: unknown): Conversation[] {
  return Array.isArray(value) ? value.map(parseConversation).filter((v): v is Conversation => v !== null) : [];
}
function parseCitation(value: unknown): Citation | null {
  const item = record(value);
  if (!item) return null;
  const citation: Citation = {};
  for (const key of ["marker", "source_id", "chunk_id", "paper_id", "section", "quote", "text", "snippet"] as const)
    if (typeof item[key] === "string") citation[key] = item[key];
  for (const key of ["page_start", "page_end"] as const) if (typeof item[key] === "number") citation[key] = item[key];
  return citation;
}
function parseStoredMessages(value: unknown): StoredMessage[] {
  if (!Array.isArray(value)) return [];
  const messages: StoredMessage[] = [];
  for (const raw of value) {
    const item = record(raw);
    if (!item || (item.role !== "user" && item.role !== "assistant") || typeof item.text !== "string") continue;
    const sources = Array.isArray(item.sources)
      ? item.sources.map(parseCitation).filter((v): v is Citation => v !== null)
      : undefined;
    const steps_summary = Array.isArray(item.steps_summary)
      ? item.steps_summary.flatMap((step) => {
          const s = record(step);
          if (!s || typeof s.type !== "string") return [];
          return [
            {
              type: s.type,
              tool: typeof s.tool === "string" ? s.tool : undefined,
              query: typeof s.query === "string" ? s.query : undefined,
              summary: typeof s.summary === "string" ? s.summary : undefined,
            },
          ];
        })
      : undefined;
    messages.push({ role: item.role, text: item.text, sources, steps_summary });
  }
  return messages;
}
function parseSseData(value: unknown): SseData {
  const item = record(value);
  if (!item) return {};
  const data: SseData = {};
  for (const key of ["stage", "message", "tool", "query", "summary", "text"] as const)
    if (typeof item[key] === "string") data[key] = item[key];
  if (Array.isArray(item.items))
    data.items = item.items.flatMap((raw) => {
      const paper = parsePaper(raw);
      if (paper) {
        const r = record(raw);
        return [{ ...paper, score: typeof r?.score === "number" ? r.score : undefined }];
      }
      const citation = parseCitation(raw);
      return citation ? [citation] : [];
    });
  for (const key of ["citations", "sources"] as const)
    if (Array.isArray(item[key])) data[key] = item[key].map(parseCitation).filter((v): v is Citation => v !== null);
  return data;
}
function assertPdfJs(value: unknown): asserts value is PdfJsModule {
  const module = record(value);
  const workerOptions = module?.GlobalWorkerOptions;
  const validWorkerOptions =
    workerOptions !== null && (typeof workerOptions === "object" || typeof workerOptions === "function");
  if (
    !module ||
    !validWorkerOptions ||
    typeof module.getDocument !== "function" ||
    typeof module.TextLayer !== "function"
  )
    throw new Error("Invalid PDF.js module");
}
function parseCreatedConversation(value: unknown): { id: string } {
  const item = record(value);
  if (!item || typeof item.id !== "string") throw new Error("The server returned an invalid conversation.");
  return { id: item.id };
}

import { ApiError, api, forgetHead, headOk, sseStream } from "./api.js";
import { $, authorsLine, busyLine, debounce, el, esc, num, scrim, skeleton, statusLine, toast } from "./dom.js";
import { renderMarkdown } from "./md.js";
import { buildLinkLayer, type LinkTarget } from "./pdflinks.js";
import { wireDropzone } from "./upload.js";
import { Worklog } from "./worklog.js";

// A chunk that fails to load (offline, or a stale build hash) would otherwise
// make the chip a dead click with no explanation.
const openPaperDrawer = (paperId: string): void => {
  void import("./drawer.js")
    .then((m) => m.openPaperDrawer(paperId))
    .catch(() => toast("Could not open the paper details — reload the page and try again."));
};

const STAGE_LABELS = {
  thinking: "thinking",
  searching_paper: "searching this paper",
  searching_corpus: "searching the corpus",
  drafting: "drafting",
};
let focusedId: string | null = null;
let libraryLoaded = false;
// ---------- PDF viewer state ----------
let pdfjs: PdfJsModule | null = null; // lazy-imported module
let pdfDoc: PdfDocument | null = null;
let pdfPaperId: string | null = null; // which paper the current doc belongs to
let pageWrappers: PageWrapper[] = []; // index 0 => page 1
let baseWidth = 612; // page 1 width at scale 1
let baseHeight = 792;
let currentScale = 1;
let fitMode = true;
let observer: IntersectionObserver | null = null;
let renderSeq = 0; // invalidates in-flight renders on reload/zoom
const renderTasks = new Set<PdfRenderTask>(); // in-flight PDF.js RenderTasks, cancellable
// ---------- chat state ----------
const chats = new Map<string, ChatState>(); // paperId -> chat state (see chatState)
// Tri-state feature flag for persistent conversations: null = unknown,
// true = backend supports them, false = fall back to the stateless
// {paper_id, messages[]} form (older backend, or non-pi provider).
let persistent: boolean | null = null;
function emptyState(): HTMLDivElement {
  return el<HTMLDivElement>(
    '<div class="chat-empty">A conversation scoped to this paper.' +
      '<span class="hint">Ask about methods, results, limitations…</span></div>',
  );
}
function chatState(paperId: string): ChatState {
  if (!chats.has(paperId)) {
    const dom = el<HTMLDivElement>('<div class="chat-turns"></div>');
    dom.appendChild(emptyState());
    chats.set(paperId, {
      messages: [], // only maintained on the stateless code path
      dom,
      streaming: false,
      controller: null,
      conversationId: null, // active persistent conversation, if any
      conversations: [], // this paper's conversations, newest first
      hydrated: false, // has the transcript been fetched for this paper?
      hydration: null, // in-flight hydrateChat promise
    });
  }
  return chats.get(paperId)!;
}
function resetChatDom(st: ChatState): void {
  st.dom.replaceChildren(emptyState());
}
// Relative, human date for the history menu.
function relTime(iso?: string): string {
  if (!iso) return "";
  const t = new Date(iso).getTime();
  if (Number.isNaN(t)) return "";
  const s = Math.max(0, (Date.now() - t) / 1000);
  if (s < 60) return "just now";
  const m = Math.floor(s / 60);
  if (m < 60) return m + " min ago";
  const h = Math.floor(m / 60);
  if (h < 24) return h + " h ago";
  const d = Math.floor(h / 24);
  if (d < 7) return d + " d ago";
  const w = Math.floor(d / 7);
  if (w < 5) return w + " w ago";
  const mo = Math.floor(d / 30);
  if (mo < 12) return mo + " mo ago";
  return Math.floor(d / 365) + " y ago";
}
// =====================================================================
// Library
// =====================================================================
let libToken = 0; // discard out-of-order library search responses
let librarySort: LibrarySort = "added";
let libraryDirection: SortDirection = "desc";
let openPaperMenu: HTMLElement | null = null;
let openPaperMenuButton: HTMLButtonElement | null = null;
let paperEditorReturnFocus: HTMLButtonElement | null = null;
let paperEditToken = 0;
let paperEditOriginal: PaperSummary | null = null; // what the form was filled from
const defaultSortDirections: Record<LibrarySort, SortDirection> = { added: "desc", title: "asc", published: "desc" };
// The list endpoint is paged, not capped: one page is what a panel can show
// without pretending to be a table, and `libraryComplete` records whether the
// server had more to give. A short page is the end of the corpus.
const LIB_PAGE = 50;
let libraryComplete = false;
let libraryOffset = 0; // rows fetched so far — the cursor for "show more"
let libraryMoreBusy = false;
function libraryYears(): { min: number | null; max: number | null } {
  return {
    min: num($<HTMLInputElement>("lib-year-min").value),
    max: num($<HTMLInputElement>("lib-year-max").value),
  };
}
function libraryFiltered(): boolean {
  const years = libraryYears();
  return !!libraryQuery() || years.min !== null || years.max !== null;
}
function libraryPath(query?: string, offset = 0): string {
  const params = new URLSearchParams({
    limit: String(LIB_PAGE),
    sort_by: librarySort,
    direction: libraryDirection,
  });
  if (offset) params.set("offset", String(offset));
  if (query) params.set("query", query);
  const years = libraryYears();
  if (years.min !== null) params.set("year_min", String(years.min));
  if (years.max !== null) params.set("year_max", String(years.max));
  return "/papers?" + params.toString();
}
// The count line is the whole answer to "is this everything?", so it says which
// of the two it is rather than leaving a round 50 to be read as a total.
export function libraryCountLine(shown: number, complete: boolean, filtered: boolean): string {
  if (!shown) return complete ? (filtered ? "no matches" : "no papers") : "";
  const noun = shown === 1 ? "paper" : "papers";
  if (!complete) return shown + " " + noun + " shown · more to load";
  return shown + " " + noun + (filtered ? " matching" : "");
}
function updateLibraryCount(): void {
  const shown = $("lib-list").querySelectorAll(".lib-item").length;
  $("lib-count").textContent = libraryCountLine(shown, libraryComplete, libraryFiltered());
}
// The fold stays shut once a filter is set unless it says so on its summary.
function updateFilterSummary(): void {
  const years = libraryYears();
  const label = years.min !== null || years.max !== null ? (years.min ?? "…") + "–" + (years.max ?? "…") : "";
  $("lib-filters-active").textContent = label;
}
function updateSortButtons() {
  document.querySelectorAll<HTMLElement>(".lib-sort button").forEach((button) => {
    const active = button.dataset.sort === librarySort;
    button.setAttribute("aria-pressed", String(active));
    (button.querySelector("span") as HTMLElement).textContent = libraryDirection === "asc" ? "↑" : "↓";
    if (active) {
      button.title = "Sorted " + (libraryDirection === "asc" ? "ascending" : "descending") + "; click to reverse";
    } else {
      button.removeAttribute("title");
    }
  });
}
function changeLibrarySort(sortBy: LibrarySort): void {
  if (sortBy === librarySort) libraryDirection = libraryDirection === "asc" ? "desc" : "asc";
  else {
    librarySort = sortBy;
    libraryDirection = defaultSortDirections[sortBy];
  }
  updateSortButtons();
  loadLibrary(libraryQuery());
}
async function loadLibrary(query?: string): Promise<void> {
  libraryLoaded = true;
  forgetPreloadedLibrary();
  const token = ++libToken;
  const list = $("lib-list");
  try {
    const papers = parsePapers(await api<unknown>(libraryPath(query)));
    if (token !== libToken) return;
    renderLibrary(papers, query);
  } catch (e) {
    if (token !== libToken) return;
    libraryError(list, e);
  }
}
// The library has no other home for its failure: the panel it would have filled
// is the place to say so.
function libraryError(list: HTMLElement, e: unknown): void {
  list.removeAttribute("aria-busy");
  list.innerHTML = "";
  list.appendChild(el('<div class="lib-empty">Could not load the library. ' + esc(errorMessage(e)) + "</div>"));
}
// The library's shape is known before its contents are: rows of title + sub.
// Six of them fill the panel without pretending to know the real count.
function showLibrarySkeleton(): void {
  const list = $("lib-list");
  list.setAttribute("aria-busy", "true");
  list.innerHTML = skeleton(["86%", "44%"]).repeat(6);
}
// A paper inside its undo window is already gone as far as the reader is
// concerned, but the server still has it — so any reload that lands during the
// window must not put the row back.
function livePapers(papers: PaperSummary[]): PaperSummary[] {
  return pendingDeletes.size ? papers.filter((p) => !pendingDeletes.has(p.paper_id)) : papers;
}
function renderLibrary(fetched: PaperSummary[], query?: string): void {
  const list = $("lib-list");
  pdfBadgeObserver?.disconnect();
  list.removeAttribute("aria-busy");
  list.innerHTML = "";
  // Paging is a server cursor, so it counts the rows the server sent, not the
  // ones that survived the filter.
  libraryOffset = fetched.length;
  libraryComplete = fetched.length < LIB_PAGE;
  const papers = livePapers(fetched);
  if (!papers.length) {
    const years = libraryYears();
    const range = years.min !== null || years.max !== null ? (years.min ?? "…") + "–" + (years.max ?? "…") : "";
    list.appendChild(
      el(
        '<div class="lib-empty">' +
          (query || range
            ? "No papers match " +
              [query ? "“" + esc(query) + "”" : "", range ? "the years " + esc(range) : ""]
                .filter(Boolean)
                .join(" in ") +
              "."
            : "The library is empty. Add a PDF below, or grow the corpus from the Ask view.") +
          "</div>",
      ),
    );
    updateLibraryCount();
    return;
  }
  appendLibrary(papers);
}
// Appending is what "show more" does; the reset path uses it too so a row is
// built exactly one way.
function appendLibrary(papers: PaperSummary[]): void {
  const list = $("lib-list");
  for (const p of papers) {
    const row = el('<div class="lib-item-wrap" role="listitem"></div>');
    const item = el(
      '<button type="button" class="lib-item">' +
        '<span class="li-title">' +
        esc(p.title || p.paper_id) +
        "</span>" +
        '<span class="li-sub">' +
        esc([authorsLine(p.authors, 1), p.year].filter(Boolean).join(" · ") || p.paper_id) +
        "</span></button>",
    );
    const menuButton = el<HTMLButtonElement>(
      '<button type="button" class="lib-item-menu-button" title="Paper options" ' +
        'aria-label="Options for ' +
        esc(p.title || p.paper_id) +
        '" aria-haspopup="true" aria-expanded="false">⋮</button>',
    );
    const menu = el(
      '<div class="suggest paper-menu" role="menu" hidden>' +
        '<button type="button" class="paper-edit" role="menuitem">Edit details</button>' +
        '<button type="button" class="paper-refetch" role="menuitem">Re-fetch metadata</button>' +
        '<a role="menuitem" target="_blank" rel="noopener">Open PDF in new tab</a>' +
        '<button type="button" class="paper-delete" role="menuitem">Delete paper</button></div>',
    );
    item.dataset.paperId = p.paper_id;
    if (p.paper_id === focusedId) item.setAttribute("aria-current", "true");
    item.addEventListener("click", () => requestFocus(p.paper_id, p));
    menuButton.addEventListener("click", (event) => {
      event.stopPropagation();
      togglePaperMenu(menu, menuButton);
    });
    menu.querySelector<HTMLButtonElement>(".paper-edit")?.addEventListener("click", () => {
      paperEditorReturnFocus = menuButton;
      closePaperMenu();
      openPaperEditor(p);
    });
    const refetch = menu.querySelector<HTMLButtonElement>(".paper-refetch");
    refetch?.addEventListener("click", () => void refetchMetadata(p, menu, refetch));
    const openPdf = menu.querySelector<HTMLAnchorElement>("a");
    if (openPdf) {
      openPdf.href = "/papers/" + encodeURIComponent(p.paper_id) + "/pdf";
      openPdf.addEventListener("click", () => closePaperMenu());
    }
    menu.querySelector<HTMLButtonElement>(".paper-delete")?.addEventListener("click", () => {
      closePaperMenu();
      deletePaper(p);
    });
    menu.addEventListener("keydown", (event) => handlePaperMenuKeydown(event, menu));
    row.append(item, menuButton, menu);
    list.appendChild(row);
    queuePdfBadge(item, p.paper_id);
  }
  renderMoreRow();
  updateLibraryCount();
}
// The "show more" row lives at the end of the list, in the scroll, where a
// reader who has run out of rows is actually looking.
function renderMoreRow(): void {
  const list = $("lib-list");
  list.querySelector(".lib-more-row")?.remove();
  if (libraryComplete) return;
  const row = el('<div class="lib-more-row" role="listitem"></div>');
  const button = el<HTMLButtonElement>('<button type="button" class="lib-more">Show more</button>');
  button.addEventListener("click", () => void loadMoreLibrary());
  row.appendChild(button);
  list.appendChild(row);
}
// Paging appends: the rows already read stay where they were, and a failed page
// leaves the list intact with a retry in the row that asked for it.
async function loadMoreLibrary(): Promise<void> {
  if (libraryMoreBusy || libraryComplete) return;
  libraryMoreBusy = true;
  const token = libToken;
  const row = $("lib-list").querySelector<HTMLElement>(".lib-more-row");
  if (row) row.innerHTML = busyLine("loading more…");
  try {
    const papers = parsePapers(await api<unknown>(libraryPath(libraryQuery(), libraryOffset)));
    if (token !== libToken) return;
    libraryOffset += papers.length;
    libraryComplete = papers.length < LIB_PAGE;
    appendLibrary(livePapers(papers));
  } catch (error) {
    if (token !== libToken) return;
    if (row) {
      row.innerHTML = '<span class="lib-more-err">Could not load more. ' + esc(errorMessage(error)) + "</span>";
      const retry = el<HTMLButtonElement>('<button type="button" class="lib-more">Retry</button>');
      retry.addEventListener("click", () => void loadMoreLibrary());
      row.appendChild(retry);
    }
  } finally {
    libraryMoreBusy = false;
  }
}
let pdfBadgeObserver: IntersectionObserver | null | undefined;
function queuePdfBadge(item: HTMLElement, paperId: string): void {
  if (pdfBadgeObserver === undefined) {
    pdfBadgeObserver =
      typeof IntersectionObserver === "undefined"
        ? null
        : new IntersectionObserver(
            (entries) => {
              for (const entry of entries) {
                if (!entry.isIntersecting || !(entry.target instanceof HTMLElement)) continue;
                pdfBadgeObserver?.unobserve(entry.target);
                const id = entry.target.dataset.paperId;
                if (id) void markPdfBadge(entry.target, id);
              }
            },
            { root: $("lib-list"), rootMargin: "100px" },
          );
  }
  if (pdfBadgeObserver) pdfBadgeObserver.observe(item);
  else void markPdfBadge(item, paperId);
}
async function markPdfBadge(item: HTMLElement, paperId: string): Promise<void> {
  if (await headOk("/papers/" + encodeURIComponent(paperId) + "/pdf")) {
    const sub = item.querySelector(".li-sub");
    if (sub && !sub.querySelector(".li-pdf")) sub.appendChild(el('<span class="li-pdf">PDF</span>'));
  }
}
function markSelected() {
  $("lib-list")
    .querySelectorAll<HTMLElement>(".lib-item")
    .forEach((i) => {
      if (i.dataset.paperId === focusedId) i.setAttribute("aria-current", "true");
      else i.removeAttribute("aria-current");
    });
}
// =====================================================================
// Focusing a paper
// =====================================================================
// Switching focus while a stream is running aborts it — that is the only
// destructive part (transcripts themselves persist per paper), so it is the
// only case that asks first.
function closePaperMenu(restoreFocus = false): void {
  if (!openPaperMenu) return;
  openPaperMenu.hidden = true;
  openPaperMenuButton?.setAttribute("aria-expanded", "false");
  if (restoreFocus) openPaperMenuButton?.focus();
  openPaperMenu = null;
  openPaperMenuButton = null;
}
function togglePaperMenu(menu: HTMLElement, button: HTMLButtonElement): void {
  if (openPaperMenu === menu) {
    closePaperMenu(true);
    return;
  }
  closePaperMenu();
  openPaperMenu = menu;
  openPaperMenuButton = button;
  menu.hidden = false;
  button.setAttribute("aria-expanded", "true");
  menu.querySelector<HTMLElement>("[role=menuitem]")?.focus();
}
function handlePaperMenuKeydown(event: KeyboardEvent, menu: HTMLElement): void {
  const items = Array.from(menu.querySelectorAll<HTMLElement>("[role=menuitem]"));
  const active = document.activeElement;
  const current = active instanceof HTMLElement ? items.indexOf(active) : -1;
  if (event.key === "Escape") {
    event.preventDefault();
    closePaperMenu(true);
  } else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
    event.preventDefault();
    const offset = event.key === "ArrowDown" ? 1 : -1;
    items[(current + offset + items.length) % items.length]?.focus();
  }
}
function openPaperEditor(paper: PaperSummary): void {
  paperEditToken += 1;
  paperEditOriginal = paper;
  $<HTMLInputElement>("paper-edit-id").value = paper.paper_id;
  $<HTMLInputElement>("paper-edit-title").value = paper.title || "";
  $<HTMLInputElement>("paper-edit-authors").value = (paper.authors || []).join(", ");
  $<HTMLInputElement>("paper-edit-year").value = paper.year ? String(paper.year) : "";
  $<HTMLInputElement>("paper-edit-venue").value = paper.venue || "";
  $<HTMLInputElement>("paper-edit-doi").value = paper.doi || "";
  $<HTMLInputElement>("paper-edit-arxiv").value = paper.arxiv_id || "";
  $("paper-edit-status").textContent = "";
  $<HTMLButtonElement>("paper-edit-save").disabled = false;
  const dialog = $<HTMLDialogElement>("paper-edit-dialog");
  if (typeof dialog.showModal === "function") dialog.showModal();
  else dialog.setAttribute("open", "");
  $<HTMLInputElement>("paper-edit-title").focus();
}
function closePaperEditor(): void {
  paperEditToken += 1;
  const dialog = $<HTMLDialogElement>("paper-edit-dialog");
  if (typeof dialog.close === "function") dialog.close();
  else dialog.removeAttribute("open");
  paperEditorReturnFocus?.focus();
  paperEditorReturnFocus = null;
}
// arXiv ids come in as many shapes as the places they are copied from: a bare
// id, an abs/pdf URL, an "arXiv:" prefix. Strip the wrapper, then check the
// loose shape — the server owns identity and conflict, this only catches the
// paste that was never an arXiv id at all.
const ARXIV_MODERN = /^\d{4}\.\d{4,5}(v\d+)?$/;
const ARXIV_LEGACY = /^[a-z-]+(\.[a-z-]{2,})?\/\d{7}(v\d+)?$/;
export function normalizeArxivId(value: string): string | null {
  const id = value
    .trim()
    .toLowerCase()
    .replace(/^(https?:\/\/)?(www\.)?arxiv\.org\/(abs|pdf)\//, "")
    .replace(/^arxiv:/, "")
    .replace(/\.pdf$/, "");
  return ARXIV_MODERN.test(id) || ARXIV_LEGACY.test(id) ? id : null;
}
// ---------- enrichment diffs ----------
// Re-fetching metadata is a request whose whole point is invisible: fields
// change in a record the reader is not looking at. So the outcome is reported as
// a diff of the fields that actually moved, never as a bare "done".
const ENRICH_FIELDS: ReadonlyArray<readonly [string, (p: PaperSummary) => unknown]> = [
  ["title", (p) => p.title],
  ["authors", (p) => (p.authors || []).join(", ")],
  ["year", (p) => p.year],
  ["venue", (p) => p.venue],
  ["DOI", (p) => p.doi],
  ["arXiv ID", (p) => p.arxiv_id],
  ["source", (p) => p.source],
];
function fieldValue(value: unknown): string {
  return value == null ? "" : String(value).trim();
}
export function changedFields(before: PaperSummary, after: PaperSummary): string[] {
  return ENRICH_FIELDS.filter(([, read]) => fieldValue(read(before)) !== fieldValue(read(after))).map(
    ([label]) => label,
  );
}
// Two names, then a count: enough to know what moved without a toast that reads
// like a changelog.
export function fieldSummary(fields: string[]): string {
  const rest = fields.length - 2;
  return fields.slice(0, 2).join(", ") + (rest > 0 ? ", +" + rest + " field" + (rest === 1 ? "" : "s") : "");
}
export function enrichSummary(before: PaperSummary, after: PaperSummary): string {
  const changed = changedFields(before, after);
  return changed.length ? "Updated " + fieldSummary(changed) + "." : "No changes found.";
}
// The ⋮ menu's re-fetch: the request runs with the menu open and the item
// disabled, so the gesture has a visible home while it waits.
async function refetchMetadata(paper: PaperSummary, menu: HTMLElement, item: HTMLButtonElement): Promise<void> {
  if (item.disabled) return;
  item.disabled = true;
  const busy = el(busyLine("re-fetching…"));
  menu.appendChild(busy);
  try {
    const updated = parsePaper(
      await api<unknown>("/papers/" + encodeURIComponent(paper.paper_id) + "/enrich", { method: "POST" }),
    );
    if (!updated) throw new Error("The server returned an invalid paper.");
    if (focusedId === paper.paper_id) $("reader-title").textContent = updated.title;
    closePaperMenu();
    await loadLibrary(libraryQuery());
    toast(enrichSummary(paper, updated));
  } catch (error) {
    busy.remove();
    item.disabled = false;
    toast("Could not re-fetch metadata: " + errorMessage(error));
  }
}
// Every field present in the PATCH body is recorded server-side as
// user-protected, and a protected field is never touched by enrichment again.
// So the body carries only what the reader actually changed: sending the whole
// form would silently freeze five untouched fields on every save.
const PATCH_FIELDS: ReadonlyArray<readonly [string, (p: PaperSummary) => JsonValue]> = [
  ["title", (p) => p.title],
  ["authors", (p) => p.authors ?? []],
  ["year", (p) => p.year ?? null],
  ["venue", (p) => p.venue ?? null],
  ["doi", (p) => p.doi ?? null],
  ["arxiv_id", (p) => p.arxiv_id ?? null],
];
function paperPatchBody(edited: PaperSummary, original: PaperSummary | null): Record<string, JsonValue> {
  const body: Record<string, JsonValue> = {};
  for (const [key, read] of PATCH_FIELDS) {
    const next = read(edited);
    if (!original || JSON.stringify(read(original)) !== JSON.stringify(next)) body[key] = next;
  }
  return body;
}
async function savePaperDetails(): Promise<void> {
  const token = paperEditToken;
  const paperId = $<HTMLInputElement>("paper-edit-id").value;
  const title = $<HTMLInputElement>("paper-edit-title").value.trim();
  const yearValue = $<HTMLInputElement>("paper-edit-year").value;
  if (!paperId || !title) return;
  const arxivInput = $<HTMLInputElement>("paper-edit-arxiv");
  const arxivRaw = arxivInput.value.trim();
  const arxivId = arxivRaw ? normalizeArxivId(arxivRaw) : null;
  if (arxivRaw && !arxivId) {
    statusLine($("paper-edit-status"), "That does not look like an arXiv ID — try 2304.11060.", "error");
    arxivInput.focus();
    return;
  }
  // What the form says, as a paper record: the PATCH body and the yardstick for
  // whatever the server's own enrichment sends back.
  const edited: PaperSummary = {
    paper_id: paperId,
    title,
    authors: $<HTMLInputElement>("paper-edit-authors")
      .value.split(",")
      .map((author) => author.trim())
      .filter(Boolean),
    year: yearValue ? Number(yearValue) : null,
    venue: $<HTMLInputElement>("paper-edit-venue").value.trim() || null,
    doi: $<HTMLInputElement>("paper-edit-doi").value.trim() || null,
    arxiv_id: arxivId,
  };
  const save = $<HTMLButtonElement>("paper-edit-save");
  save.disabled = true;
  statusLine($("paper-edit-status"), "Saving…");
  try {
    const updated = parsePaper(
      await api<unknown>("/papers/" + encodeURIComponent(paperId), {
        method: "PATCH",
        body: paperPatchBody(edited, paperEditOriginal),
      }),
    );
    if (!updated) throw new Error("The server returned an invalid paper.");
    if (focusedId === paperId) {
      $("reader-title").textContent = updated.title;
    }
    if (token === paperEditToken) closePaperEditor();
    await loadLibrary(libraryQuery());
    // Setting an arXiv ID makes the server re-enrich, so the saved record can
    // come back carrying more than was typed. Say what it added.
    const diff = changedFields(edited, updated);
    toast(
      diff.length ? "Paper details saved · enrichment updated " + fieldSummary(diff) + "." : "Paper details saved.",
    );
  } catch (error) {
    if (token === paperEditToken) statusLine($("paper-edit-status"), errorMessage(error), "error");
  } finally {
    if (token === paperEditToken) save.disabled = false;
  }
}
// ---------- deferred delete ----------
// Deleting a paper takes effect immediately in the list but only reaches the
// API once the undo window closes. Nothing is confirmed up front; the toast
// itself is the confirmation, and Undo simply never fires the request.
const UNDO_MS = 6000;
const pendingDeletes = new Map<string, ReturnType<typeof setTimeout>>();
function libraryQuery(): string {
  return $<HTMLInputElement>("lib-search").value.trim();
}
function libraryRow(paperId: string): HTMLElement | null {
  return (
    Array.from($("lib-list").querySelectorAll<HTMLElement>(".lib-item"))
      .find((candidate) => candidate.dataset.paperId === paperId)
      ?.closest(".lib-item-wrap") ?? null
  );
}
function deletePaper(paper: PaperSummary): void {
  // One pending delete at a time: a second gesture commits the first, so the
  // list never disagrees with the corpus about more than the newest row.
  flushPendingDeletes();
  libraryRow(paper.paper_id)?.remove();
  updateLibraryCount();
  pendingDeletes.set(
    paper.paper_id,
    setTimeout(() => void commitDelete(paper.paper_id), UNDO_MS),
  );
  toast(
    "Deleted “" + (paper.title || paper.paper_id) + "”.",
    { label: "Undo", run: () => undoDelete(paper.paper_id) },
    UNDO_MS,
  );
}
function undoDelete(paperId: string): void {
  const timer = pendingDeletes.get(paperId);
  if (timer === undefined) return; // already committed — nothing left to undo
  clearTimeout(timer);
  pendingDeletes.delete(paperId);
  void loadLibrary(libraryQuery()); // the paper was never deleted server-side
}
// Fire the real DELETE. The focused paper keeps its reader until this point —
// clearing it on the optimistic removal would make Undo the jarring gesture.
async function commitDelete(paperId: string): Promise<void> {
  const timer = pendingDeletes.get(paperId);
  if (timer === undefined) return;
  clearTimeout(timer);
  pendingDeletes.delete(paperId);
  try {
    await api("/papers/" + encodeURIComponent(paperId), { method: "DELETE" });
  } catch (error) {
    toast("Could not delete the paper: " + errorMessage(error));
    await loadLibrary(libraryQuery());
    return;
  }
  // The cursor counts rows the server still has; one fewer of them now, or
  // "show more" would page past a paper.
  if (libraryOffset > 0) libraryOffset -= 1;
  chats.delete(paperId);
  if (focusedId !== paperId) return;
  focusedId = null;
  try {
    localStorage.removeItem("sciquery.read.paper");
  } catch {
    /* private mode */
  }
  clearViewer();
  const readerTitle = $("reader-title");
  readerTitle.textContent = "No paper focused";
  readerTitle.classList.remove("focused");
  readerState('<span class="big">Paper deleted.</span><p>Choose another paper from the library.</p>');
}
function flushPendingDeletes(): void {
  for (const paperId of Array.from(pendingDeletes.keys())) void commitDelete(paperId);
}
// The undo window cannot survive the page, so an unloading document commits
// everything still pending with a request that outlives it. Only a real unload
// counts: a Cmd-Tab away hides the document without ending it, and committing
// there would leave an Undo button on screen that no longer undoes anything.
function flushPendingDeletesOnUnload(): void {
  for (const [paperId, timer] of pendingDeletes) {
    clearTimeout(timer);
    void fetch("/papers/" + encodeURIComponent(paperId), { method: "DELETE", keepalive: true }).catch(() => {});
  }
  pendingDeletes.clear();
}
function requestFocus(paperId: string, meta?: PaperSummary): void {
  if (paperId === focusedId) {
    closeOverlays();
    return;
  }
  // Switching mid-stream stops the stream instead of asking permission: the
  // partial answer settles into the transcript, so nothing is actually lost and
  // there is no decision worth a modal. The toast says what happened.
  const st = focusedId ? chats.get(focusedId) : null;
  if (st?.streaming && st.controller) {
    st.controller.abort();
    toast("Stopped the previous answer.");
  }
  focusPaper(paperId, meta);
}
async function focusPaper(paperId: string, meta?: PaperSummary): Promise<void> {
  flushPendingDeletes(); // navigating away supersedes the undo window
  focusedId = paperId;
  try {
    localStorage.setItem("sciquery.read.paper", paperId);
  } catch {
    /* private mode */
  }
  markSelected();
  closeOverlays();
  closePaperMenu();
  const title = $("reader-title");
  title.textContent = (meta && meta.title) || paperId;
  title.classList.add("focused");
  if (!meta || !meta.title) {
    api("/papers/" + encodeURIComponent(paperId))
      .then((value: unknown) => {
        const p = parsePaper(value);
        if (!p) return;
        if (focusedId === paperId) {
          title.textContent = p.title || paperId;
        }
      })
      .catch(() => {});
  }
  swapChat(paperId);
  hydrateChat(paperId);
  await loadPdf(paperId);
}
// A detached per-paper transcript never passed through app.ts's markSettled, so
// re-attaching it would replay every turn's entrance animation at once. Turns
// that were already produced are settled before they go back on screen.
function markTurnsSettled(dom: HTMLElement): void {
  dom.querySelectorAll<HTMLElement>(".turn").forEach((turn) => {
    turn.classList.add("settled");
  });
}
function swapChat(paperId: string): void {
  const log = $("chat-log");
  const st = chatState(paperId);
  closeHistoryMenu();
  markTurnsSettled(st.dom);
  log.replaceChildren(st.dom);
  updateChatHeader(paperId);
  // One send button, many papers: it now speaks for this one.
  setChatSendMode(paperId, st.streaming);
  log.scrollTop = log.scrollHeight;
}
// Reflect the current paper's state in the panel header: the "New" button
// only matters when there is something to clear, the history menu only when
// there are past conversations.
function updateChatHeader(paperId: string): void {
  const st = chats.get(paperId);
  const hasTurns = !!(st && st.dom.querySelector(".turn"));
  $("chat-clear").hidden = !hasTurns;
  const convs = (st && st.conversations) || [];
  $("chat-history").hidden = convs.length === 0;
}
// =====================================================================
// PDF viewer
// =====================================================================
async function ensurePdfjs(): Promise<PdfJsModule> {
  if (pdfjs) return pdfjs;
  const imported: unknown = await import("pdfjs-dist");
  assertPdfJs(imported);
  imported.GlobalWorkerOptions.workerSrc = pdfWorkerUrl;
  pdfjs = imported;
  return imported;
}
function cancelRenderTasks() {
  for (const t of renderTasks) {
    try {
      t.cancel();
    } catch {
      /* already settled */
    }
  }
  renderTasks.clear();
}
function clearViewer() {
  renderSeq += 1;
  cancelRenderTasks();
  if (observer) {
    observer.disconnect();
    observer = null;
  }
  if (pdfDoc) {
    pdfDoc.destroy().catch(() => {});
    pdfDoc = null;
  }
  pdfPaperId = null;
  pageWrappers = [];
  $("pdf-pages").innerHTML = "";
  $("page-ind").hidden = true;
  $("zoom-tools").hidden = true;
  $("reader-state").innerHTML = "";
}
function readerState(html: string): HTMLElement {
  const node = $("reader-state");
  node.innerHTML = html;
  return node;
}
async function loadPdf(paperId: string): Promise<void> {
  clearViewer();
  readerState(busyLine("opening the pdf…"));
  let lib: PdfJsModule;
  try {
    lib = await ensurePdfjs();
  } catch {
    readerState(
      '<span class="big">The PDF engine failed to load.</span>' +
        "<p>The PDF engine could not be loaded. The library and chat still work.</p>",
    );
    return;
  }
  let doc: PdfDocument;
  try {
    doc = await lib.getDocument({ url: "/papers/" + encodeURIComponent(paperId) + "/pdf" }).promise;
  } catch (e) {
    if (focusedId !== paperId) return;
    showNoPdfState(paperId, e);
    return;
  }
  if (focusedId !== paperId) {
    doc.destroy().catch(() => {});
    return;
  }
  pdfDoc = doc;
  pdfPaperId = paperId;
  const page1 = await doc.getPage(1);
  const vp1 = page1.getViewport({ scale: 1 });
  baseWidth = vp1.width;
  baseHeight = vp1.height;
  fitMode = true;
  currentScale = fitScale();
  readerState("");
  $("zoom-tools").hidden = false;
  const ind = $("page-ind");
  ind.hidden = false;
  ind.textContent = "p. 1 / " + doc.numPages;
  buildPages();
}
function showNoPdfState(paperId: string, err: unknown): void {
  const details = record(err);
  const message = errorMessage(err);
  const missing =
    details?.status === 404 ||
    /missing/i.test(String(details?.name ?? "")) ||
    /404|missing|unexpected server response/i.test(message);
  const node = readerState(
    '<span class="big">' +
      (missing ? "No PDF stored for this paper." : "Could not open this PDF.") +
      "</span>" +
      "<p>" +
      (missing
        ? "The record is in the corpus, but there is no file to render. Upload the paper's PDF to read it here — it is ingested like any other upload."
        : esc(message || "Unknown error") + "</p><p>You can retry, or upload a fresh copy.") +
      '</p><div class="actions"></div>',
  );
  const actions = node.querySelector<HTMLElement>(".actions");
  if (!actions) return;
  const uploadBtn = el('<button type="button" class="btn primary">Upload a PDF</button>');
  uploadBtn.addEventListener("click", () => $("read-file").click());
  actions.appendChild(uploadBtn);
  if (!missing) {
    const retry = el('<button type="button" class="btn ghost">Retry</button>');
    retry.addEventListener("click", () => loadPdf(paperId));
    actions.appendChild(retry);
  }
}
function fitScale(): number {
  const avail = Math.max(320, $("pdf-scroll").clientWidth - 48);
  return Math.min(2.4, Math.max(0.4, avail / baseWidth));
}
function buildPages(): void {
  const seq = ++renderSeq;
  cancelRenderTasks();
  const container = $("pdf-pages");
  container.innerHTML = "";
  pageWrappers = [];
  if (observer) observer.disconnect();
  observer = new IntersectionObserver(onIntersect, { root: $("pdf-scroll"), rootMargin: "600px 0px" });
  const doc = pdfDoc;
  if (!doc) return;
  for (let n = 1; n <= doc.numPages; n++) {
    const w = el<PageWrapper>(
      '<div class="pdf-page" data-page="' + n + '"><span class="page-no">' + n + "</span></div>",
    );
    w.style.width = Math.round(baseWidth * currentScale) + "px";
    w.style.height = Math.round(baseHeight * currentScale) + "px";
    w.__page = n;
    w.__rendered = false;
    w.__seq = seq;
    container.appendChild(w);
    pageWrappers.push(w);
    observer.observe(w);
  }
}
function onIntersect(entries: IntersectionObserverEntry[]): void {
  for (const entry of entries) {
    if (entry.isIntersecting && entry.target instanceof HTMLDivElement) renderPage(entry.target as PageWrapper);
  }
}
// A cancelled render is zoom churn, not a failure — only a real one earns the
// inline retry state.
function renderCancelled(error: unknown): boolean {
  const name = record(error)?.name;
  return name === "RenderingCancelledException" || name === "AbortError";
}
// Quiet, in-place failure: the page keeps its slot in the scroll and offers to
// try again, rather than sitting blank with no explanation.
function pageFailed(wrapper: PageWrapper): void {
  wrapper.__rendered = false;
  wrapper.querySelector(".page-fail")?.remove();
  const box = el(
    '<div class="page-fail"><span class="mono">page ' +
      wrapper.__page +
      ' failed to render</span><button type="button" class="retry">retry</button></div>',
  );
  box.querySelector<HTMLButtonElement>(".retry")?.addEventListener("click", () => {
    box.remove();
    void renderPage(wrapper);
  });
  wrapper.appendChild(box);
}
async function renderPage(wrapper: PageWrapper): Promise<void> {
  if (wrapper.__rendered || !pdfDoc) return;
  wrapper.__rendered = true;
  const seq = wrapper.__seq;
  const n = wrapper.__page;
  let page: PdfPage;
  try {
    page = await pdfDoc.getPage(n);
  } catch (error) {
    if (seq === renderSeq && !renderCancelled(error)) pageFailed(wrapper);
    return;
  }
  if (seq !== renderSeq) return;
  const viewport = page.getViewport({ scale: currentScale });
  wrapper.style.width = Math.round(viewport.width) + "px";
  wrapper.style.height = Math.round(viewport.height) + "px";
  wrapper.style.setProperty("--scale-factor", String(viewport.scale));
  const canvas = document.createElement("canvas");
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.floor(viewport.width * ratio);
  canvas.height = Math.floor(viewport.height * ratio);
  canvas.style.width = Math.round(viewport.width) + "px";
  canvas.style.height = Math.round(viewport.height) + "px";
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const task = page.render({
    canvasContext: ctx,
    viewport,
    transform: ratio !== 1 ? [ratio, 0, 0, ratio, 0, 0] : null,
  });
  renderTasks.add(task);
  try {
    await task.promise;
  } catch (error) {
    if (seq === renderSeq && !renderCancelled(error)) pageFailed(wrapper);
    return;
  } finally {
    renderTasks.delete(task);
  }
  if (seq !== renderSeq) return;
  // Swap: the stale, CSS-stretched canvas a zoom left behind only disappears
  // once its sharp replacement is in the DOM, so the page never goes blank.
  const stale = wrapper.querySelector("canvas");
  wrapper.appendChild(canvas);
  stale?.remove();
  wrapper.querySelector(".page-fail")?.remove();
  wrapper.classList.remove("layer-failed");
  // Link annotations: citations, cross-references, external URLs. Rebuilt with
  // the page, so zoom and resize never leave a stale hitbox behind.
  const doc = pdfDoc;
  if (doc) {
    try {
      const links = await buildLinkLayer(page, viewport, doc, (target) => void jumpToDestination(target));
      if (seq !== renderSeq) return;
      if (links) wrapper.appendChild(links);
    } catch {
      // Links unavailable; the page image still reads. Marked, not surfaced.
      wrapper.classList.add("layer-failed");
    }
  }
  // Text layer for selection.
  try {
    const textDiv = el<HTMLDivElement>('<div class="textLayer"></div>');
    const lib = pdfjs;
    if (!lib) return;
    const layer = new lib.TextLayer({
      textContentSource: page.streamTextContent(),
      container: textDiv,
      viewport,
    });
    await layer.render();
    if (seq !== renderSeq) return;
    wrapper.appendChild(textDiv);
  } catch {
    // Selection unavailable; the page image still reads. Marked, not surfaced.
    wrapper.classList.add("layer-failed");
  }
}
// Zoom in two beats. First every wrapper — and whatever canvas it already
// holds — is restyled to the new size, so the pages resize under the cursor
// with no repaint at all. Then the visible ones re-render sharp and swap in.
// Blurry-then-sharp; never blank-then-sharp.
function stretchPages(ratio: number): void {
  for (const wrapper of pageWrappers) {
    const width = Math.round(Number.parseFloat(wrapper.style.width) * ratio);
    const height = Math.round(Number.parseFloat(wrapper.style.height) * ratio);
    wrapper.style.width = width + "px";
    wrapper.style.height = height + "px";
    const canvas = wrapper.querySelector("canvas");
    if (canvas) {
      canvas.style.width = width + "px";
      canvas.style.height = height + "px";
    }
    // Hitboxes and selection rects do not survive a stretch, so drop them
    // now; renderPage rebuilds both at the new scale.
    wrapper.querySelector(".linkLayer")?.remove();
    wrapper.querySelector(".textLayer")?.remove();
  }
}
// Re-observing the same wrappers replays an initial intersection entry for
// each, which is what puts the visible pages at the front of the render queue.
function requeuePages(): void {
  const seq = ++renderSeq;
  cancelRenderTasks();
  const scrollEl = $("pdf-scroll");
  // Same 600px lookahead the observer uses, so "worth keeping" and "about to
  // be re-rendered" describe the same set of pages.
  const top = scrollEl.scrollTop - 600;
  const bottom = scrollEl.scrollTop + scrollEl.clientHeight + 600;
  // Only the pages near the viewport are worth keeping a stale bitmap for; the
  // rest go back to being plain placeholders. Collected first, removed after,
  // so measuring hundreds of pages never interleaves reads with writes.
  const drop: Element[] = [];
  for (const wrapper of pageWrappers) {
    wrapper.__rendered = false;
    wrapper.__seq = seq;
    if (wrapper.offsetTop + wrapper.offsetHeight < top || wrapper.offsetTop > bottom) {
      const canvas = wrapper.querySelector("canvas");
      if (canvas) drop.push(canvas);
    }
  }
  for (const canvas of drop) canvas.remove();
  if (!observer) return;
  observer.disconnect();
  for (const wrapper of pageWrappers) observer.observe(wrapper);
}
function rescale(newScale: number, keepFit: boolean): void {
  if (!pdfDoc) return;
  fitMode = !!keepFit;
  const scale = Math.min(3, Math.max(0.3, newScale));
  const ratio = scale / currentScale;
  if (Math.abs(ratio - 1) < 0.001) return; // a fit that changes nothing
  currentScale = scale;
  const scrollEl = $("pdf-scroll");
  const anchor = currentPage();
  stretchPages(ratio);
  const target = pageWrappers[anchor - 1];
  if (target) scrollEl.scrollTop = target.offsetTop - 18;
  requeuePages();
}
function currentPage(): number {
  const scrollEl = $("pdf-scroll");
  const y = scrollEl.scrollTop + scrollEl.clientHeight * 0.35;
  let cur = 1;
  for (const w of pageWrappers) {
    if (w.offsetTop <= y) cur = w.__page;
    else break;
  }
  return cur;
}
export function jumpToPage(n: number, offsetY = 0): void {
  if (!pageWrappers.length) return;
  const w = pageWrappers[Math.min(Math.max(1, n), pageWrappers.length) - 1];
  // Every page has a placeholder wrapper from the start, so this works whether
  // or not the target has been rendered yet; the observer renders it on arrival.
  $("pdf-scroll").scrollTo({ top: Math.max(0, w.offsetTop + offsetY - 18), behavior: "smooth" });
  w.classList.remove("flash");
  void w.offsetWidth;
  w.classList.add("flash");
}
// Follow a link's destination: the page, then the destination's own y on that
// page when it pins one (XYZ and FitH dests do; Fit dests do not).
async function jumpToDestination(target: LinkTarget): Promise<void> {
  let offset = 0;
  const doc = pdfDoc;
  if (doc && target.y !== null) {
    try {
      const page = await doc.getPage(Math.min(Math.max(1, target.page), doc.numPages));
      const [, top] = page.getViewport({ scale: currentScale }).convertToViewportPoint(0, target.y);
      if (Number.isFinite(top)) offset = Math.max(0, top);
    } catch {
      /* fall back to the top of the page */
    }
  }
  jumpToPage(target.page, offset);
}
// =====================================================================
// Chat
// =====================================================================
function stageStatus(wl: Worklog, data: SseData): void {
  const knownStage =
    data.stage && data.stage in STAGE_LABELS ? STAGE_LABELS[data.stage as keyof typeof STAGE_LABELS] : undefined;
  wl.status(data.message || knownStage || data.stage || "working");
}
function passageDetail(items: Array<Citation | CorpusItem> = []): HTMLElement {
  const box = el("<span></span>");
  for (const it of items.filter((item): item is Citation => !("title" in item)).slice(0, 6)) {
    const loc =
      "p. " +
      (it.page_start ?? "?") +
      (it.page_end && it.page_end !== it.page_start ? "–" + it.page_end : "") +
      (it.section ? " · " + it.section : "");
    const row = el(
      '<button type="button" class="passage-row"><span class="p-loc">' +
        esc(loc) +
        "</span>" +
        esc(String(it.snippet || "").slice(0, 160)) +
        "</button>",
    );
    row.addEventListener("click", () => {
      if (it.page_start) jumpToPage(it.page_start);
    });
    box.appendChild(row);
  }
  return box;
}
function corpusDetail(items: Array<Citation | CorpusItem> = []): HTMLElement {
  const box = el("<span></span>");
  for (const it of items.filter((item): item is CorpusItem => "title" in item).slice(0, 5)) {
    const card = el(
      '<span class="corpus-card"><span class="cc-title">' +
        esc(it.title || it.paper_id) +
        "</span>" +
        '<span class="cc-sub">' +
        esc([authorsLine(it.authors, 2), it.year].filter(Boolean).join(" · ")) +
        (typeof it.score === "number" ? ' · <span class="mono">' + it.score.toFixed(3) + "</span>" : "") +
        "</span></span>",
    );
    const open = el('<button type="button" class="cc-open">Open in reader</button>');
    open.addEventListener("click", () => requestFocus(it.paper_id));
    card.appendChild(open);
    box.appendChild(card);
  }
  return box;
}
// Extract the `[S#]` citation markers referenced in a chat answer's text.
function markerSet(text: string): Set<string> {
  return new Set(
    Array.from(text.matchAll(/\[(S\d+)\]/g), (m) => m[1]).filter((marker): marker is string => marker !== undefined),
  );
}
// Filter citation/source items down to those whose marker (or legacy
// source_id) key is actually referenced by `text`'s [S#] markers.
function citationsFor(text: string, items: Citation[] = []): Citation[] {
  const markers = markerSet(text);
  return items.filter((c) => {
    const marker = c.marker || c.source_id;
    return marker !== undefined && markers.has(marker);
  });
}
// `target` lets a finished answer replace the live streaming element in place,
// so the citation-resolved render settles into the text the reader is already
// looking at instead of tearing it down and appending a fresh copy.
function renderChatAnswer(
  turn: ChatTurn,
  data: { text: string; citations?: Citation[]; sources?: Citation[] },
  target?: HTMLDivElement | null,
): void {
  const citations = citationsFor(data.text, data.citations || data.sources);
  const byMarker = new Map(
    citations.flatMap((c) => {
      const marker = c.marker || c.source_id;
      return marker ? [[marker, c] as const] : [];
    }),
  );
  const ans = target || el<HTMLDivElement>('<div class="turn-a"></div>');
  ans.classList.remove("streaming");
  ans.innerHTML = renderMarkdown(data.text, { validMarker: (marker: string) => byMarker.has(marker) });
  ans.querySelectorAll<HTMLElement>(".cite[data-marker]").forEach((chip) => {
    const marker = chip.dataset.marker;
    const cit = marker ? byMarker.get(marker) : undefined;
    if (!cit) return;
    const inPaper = !cit.paper_id || cit.paper_id === pdfPaperId;
    if (!inPaper) chip.classList.add("xref");
    if (cit.quote) chip.title = "“" + cit.quote + "”";
    chip.addEventListener("click", () => {
      if (inPaper && cit.page_start) jumpToPage(cit.page_start);
      else if (!inPaper && cit.paper_id) openPaperDrawer(cit.paper_id);
    });
  });
  if (!target) turn.appendChild(ans);
}
function chatError(turn: ChatTurn, message: string, onRetry: () => void): void {
  const box = el(
    '<div class="turn-err">' + esc(message) + '<br><button type="button" class="retry">Try again</button></div>',
  );
  box.querySelector<HTMLElement>(".retry")?.addEventListener("click", () => {
    box.remove();
    onRetry();
  });
  turn.appendChild(box);
}
function friendlyStreamError(e: unknown): string {
  if (e instanceof ApiError && e.status === 404) {
    return "Chat isn't available on this server yet — the /chat/stream endpoint hasn't been deployed. The reader and library still work.";
  }
  if (e instanceof DOMException && e.name === "AbortError") return "Stopped.";
  return "The stream broke: " + errorMessage(e);
}
// =====================================================================
// Persistent conversations
// =====================================================================
// A stored assistant message keeps `sources` (each with a `source_id`
// marker); reshape them into the citation form renderChatAnswer expects.
function citationsFromSources(sources: Citation[] | undefined, text: string): Citation[] {
  if (!Array.isArray(sources)) return [];
  return citationsFor(text, sources).map((s) => ({
    marker: s.marker || s.source_id,
    chunk_id: s.chunk_id,
    paper_id: s.paper_id,
    page_start: s.page_start,
    page_end: s.page_end,
    quote: s.quote || (s.text ? String(s.text).slice(0, 200) : undefined),
  }));
}
// Render a stored steps_summary as the quiet, collapsed marginalia a finished
// live worklog leaves behind.
function renderStoredSteps(turn: ChatTurn, steps: StoredStep[] = []): void {
  const rows = [];
  let pending = null;
  for (const s of steps || []) {
    if (!s) continue;
    if (s.type === "tool_start") pending = { tool: s.tool, query: s.query, summary: null };
    else if (s.type === "tool_result") {
      rows.push({ tool: s.tool || (pending && pending.tool), query: pending && pending.query, summary: s.summary });
      pending = null;
    }
  }
  if (!rows.length) {
    for (const s of steps || []) if (s && s.type === "tool_start") rows.push({ tool: s.tool, query: s.query });
  }
  const n = rows.length;
  if (!n) return;
  const wrap = el('<div class="worklog"></div>');
  const det = el(
    '<details class="marginalia"><summary>§ ' +
      n +
      " step" +
      (n === 1 ? "" : "s") +
      '</summary><div class="marginalia-steps"></div></details>',
  );
  const stepsEl = det.querySelector<HTMLElement>(".marginalia-steps");
  if (!stepsEl) return;
  for (const r of rows) {
    const label =
      r.summary ||
      (r.query
        ? (r.tool === "search_corpus" ? "searched the corpus for " : "searched this paper for ") + "“" + r.query + "”"
        : (r.tool || "tool") + " completed");
    stepsEl.appendChild(el('<div class="marginalia-step">▸ ' + esc(label) + "</div>"));
  }
  wrap.appendChild(det);
  turn.appendChild(wrap);
}
// A stored question whose assistant reply is missing or empty — the model
// returned nothing, and the turn was persisted anyway. Give it the same inline
// error affordance the live path uses rather than letting it dangle silently.
function unansweredTurn(paperId: string, turn: ChatTurn): void {
  turn.__conv = chatState(paperId).conversationId;
  chatError(turn, "No answer was recorded for this question.", () => {
    // The server appends the retried question and its answer at the end of the
    // conversation, so the turn moves there too — otherwise a reload shows the
    // question twice, once in place and once where the answer landed.
    turn.parentElement?.appendChild(turn);
    void runChatTurn(paperId, turn);
  });
}
// Rebuild the panel from a stored transcript (ordered user/assistant messages).
function renderTranscript(paperId: string, messages: StoredMessage[]): void {
  const st = chatState(paperId);
  st.dom.innerHTML = "";
  if (!messages || !messages.length) {
    st.dom.appendChild(emptyState());
    return;
  }
  let turn: ChatTurn | null = null;
  for (const m of messages) {
    if (m.role === "user") {
      if (turn) unansweredTurn(paperId, turn); // the previous question never got a reply
      turn = el<ChatTurn>('<div class="turn"><div class="turn-q">' + esc(m.text) + "</div></div>");
      turn.__msg = m.text;
      st.dom.appendChild(turn);
    } else if (m.role === "assistant") {
      if (!turn) {
        turn = el<ChatTurn>('<div class="turn"></div>');
        st.dom.appendChild(turn);
      }
      if (Array.isArray(m.steps_summary) && m.steps_summary.length) renderStoredSteps(turn, m.steps_summary);
      if (m.text.trim()) renderChatAnswer(turn, { text: m.text, citations: citationsFromSources(m.sources, m.text) });
      else unansweredTurn(paperId, turn);
      turn = null;
    }
  }
  if (turn) unansweredTurn(paperId, turn);
  markTurnsSettled(st.dom); // a stored transcript is history, not an arrival
  if (focusedId === paperId) {
    const log = $("chat-log");
    log.scrollTop = log.scrollHeight;
  }
}
// Empty stored messages (a turn the model never answered) are dropped: the
// stateless endpoint rejects blank content, so replaying them would 422.
function statelessFrom(messages: StoredMessage[]): ChatMessage[] {
  return (messages || []).filter((m) => m.text.trim()).map((m) => ({ role: m.role, content: m.text }));
}
// On focus, load the paper's most recent conversation and render its
// transcript. Runs once per paper; silently disables persistence if the
// endpoints are absent (older backend).
async function hydrateChat(paperId: string): Promise<void> {
  if (persistent === false) return;
  const st = chatState(paperId);
  if (st.hydration) return st.hydration;
  if (st.hydrated) return;
  st.hydration = (async () => {
    st.hydrated = true;
    let convs: Conversation[];
    try {
      convs = parseConversations(await api<unknown>("/conversations?paper_id=" + encodeURIComponent(paperId)));
    } catch (e) {
      st.hydrated = false;
      if (e instanceof ApiError && e.status === 404) persistent = false;
      return;
    }
    persistent = true;
    st.conversations = convs;
    // Never clobber turns the user has already produced while we were fetching.
    const hasTurns = !!st.dom.querySelector(".turn");
    if (st.conversations.length && !hasTurns) {
      const latest = st.conversations[0];
      st.conversationId = latest.id;
      let messages: StoredMessage[] | null;
      try {
        messages = parseStoredMessages(
          await api<unknown>("/conversations/" + encodeURIComponent(latest.id) + "/messages"),
        );
      } catch {
        messages = null;
      }
      if (messages) {
        st.messages = statelessFrom(messages);
        renderTranscript(paperId, messages);
      }
    }
    if (focusedId === paperId) updateChatHeader(paperId);
  })();
  try {
    await st.hydration;
  } finally {
    st.hydration = null;
  }
}
// POST /conversations and mirror the result into st (conversationId +
// optimistic conversations entry). On 404 (older, non-persistent backend)
// sets `persistent = false` and returns null instead of throwing; other
// errors rethrow for the caller.
async function createConversation(paperId: string, st: ChatState): Promise<string | null> {
  try {
    const conv = parseCreatedConversation(
      await api<unknown>("/conversations", { method: "POST", body: { paper_id: paperId } }),
    );
    persistent = true;
    st.conversationId = conv.id;
    st.conversations = [
      { id: conv.id, paper_id: paperId, title: null, updated_at: new Date().toISOString() },
      ...(st.conversations || []),
    ];
    return st.conversationId;
  } catch (e) {
    if (e instanceof ApiError && e.status === 404) {
      persistent = false;
      return null;
    }
    throw e;
  }
}
// Ensure the focused paper has a conversation to post into. Returns the
// conversation id, or null when running in stateless fallback mode.
async function ensureConversation(paperId: string): Promise<string | null> {
  if (persistent === false) return null;
  const st = chatState(paperId);
  if (st.hydration) await st.hydration;
  else if (!st.hydrated) await hydrateChat(paperId);
  if (persistent !== true) return null;
  if (st.conversationId) return st.conversationId;
  if (st.conversations && st.conversations.length) {
    st.conversationId = st.conversations[0].id;
    return st.conversationId;
  }
  try {
    return await createConversation(paperId, st);
  } catch {
    return null; // transient error — the stateless form still works on a pi backend
  }
}
async function loadConversation(paperId: string, convId: string): Promise<void> {
  const st = chatState(paperId);
  if (st.streaming) {
    toast("Wait for the current answer to finish.");
    return;
  }
  let messages: StoredMessage[];
  try {
    messages = parseStoredMessages(await api<unknown>("/conversations/" + encodeURIComponent(convId) + "/messages"));
  } catch {
    toast("Could not open that conversation.");
    return;
  }
  if (focusedId !== paperId) return;
  st.conversationId = convId;
  st.messages = statelessFrom(messages);
  renderTranscript(paperId, messages || []);
  updateChatHeader(paperId);
}
async function archiveConversation(paperId: string, convId: string): Promise<void> {
  const st = chatState(paperId);
  if (st.streaming) {
    toast("Wait for the current answer to finish.");
    return;
  }
  try {
    await api("/conversations/" + encodeURIComponent(convId), { method: "DELETE" });
  } catch {
    toast("Could not archive that conversation.");
    return;
  }
  st.conversations = (st.conversations || []).filter((c) => c.id !== convId);
  if (st.conversationId === convId) {
    if (st.conversations.length) await loadConversation(paperId, st.conversations[0].id);
    else {
      st.conversationId = null;
      st.messages = [];
      resetChatDom(st);
    }
  }
  renderHistoryMenu(paperId);
  updateChatHeader(paperId);
}
// ---------- history menu ----------
function renderHistoryMenu(paperId: string): void {
  const st = chatState(paperId);
  const menu = $("chat-history-menu");
  menu.innerHTML = "";
  const convs = st.conversations || [];
  if (!convs.length) {
    menu.appendChild(el('<div class="empty">No past conversations.</div>'));
    return;
  }
  for (const c of convs) {
    const row = el('<div class="chat-hist-row"></div>');
    const open = el(
      '<button type="button" class="chat-hist-open" role="menuitem">' +
        '<span class="sg-title">' +
        esc(c.title || "New conversation") +
        "</span>" +
        '<span class="sg-sub">' +
        esc(relTime(c.updated_at)) +
        "</span></button>",
    );
    if (c.id === st.conversationId) open.classList.add("active");
    open.addEventListener("click", () => {
      closeHistoryMenu();
      loadConversation(paperId, c.id);
    });
    const del = el(
      '<button type="button" class="chat-hist-del" title="Archive conversation" aria-label="Archive conversation">×</button>',
    );
    del.addEventListener("click", (e) => {
      e.stopPropagation();
      archiveConversation(paperId, c.id);
    });
    row.appendChild(open);
    row.appendChild(del);
    menu.appendChild(row);
  }
}
function toggleHistoryMenu() {
  const menu = $("chat-history-menu");
  if (menu.hidden) {
    if (!focusedId) return;
    renderHistoryMenu(focusedId);
    menu.hidden = false;
    $("chat-history").setAttribute("aria-expanded", "true");
  } else {
    closeHistoryMenu();
  }
}
function closeHistoryMenu() {
  $("chat-history-menu").hidden = true;
  $("chat-history").setAttribute("aria-expanded", "false");
}
// The "New" button: start a fresh conversation for the focused paper. The old
// one stays in history. Falls back to an in-memory clear on older backends.
async function startNewConversation() {
  if (!focusedId) return;
  const paperId = focusedId;
  const st = chatState(paperId);
  if (st.streaming) {
    toast("Wait for the current answer to finish.");
    return;
  }
  if (persistent === false) {
    st.messages = [];
    st.conversationId = null;
    resetChatDom(st);
    updateChatHeader(paperId);
    return;
  }
  try {
    await createConversation(paperId, st);
  } catch {
    toast("Could not start a new conversation.");
    return;
  }
  st.messages = [];
  if (!persistent) st.conversationId = null;
  if (focusedId !== paperId) return;
  resetChatDom(st);
  updateChatHeader(paperId);
}
// The ask button doubles as the stop control: a dead, disabled button through
// the one stretch where the reader might want to interrupt is the wrong
// affordance. Streaming turns it into a red-outlined "Stop".
//
// There is one button and many papers, so it only ever speaks for the focused
// one: a turn settling for a paper the reader has already left must not steal
// the Stop control from the stream they are watching now.
function setChatSendMode(paperId: string, streaming: boolean): void {
  if (paperId !== focusedId) return;
  const btn = $<HTMLButtonElement>("chat-send");
  btn.disabled = false;
  btn.textContent = streaming ? "Stop" : "Ask";
  btn.classList.toggle("primary", !streaming);
  btn.classList.toggle("stop", streaming);
  btn.title = streaming ? "Stop generating" : "";
}
// Abort the live stream; runChatTurn settles whatever text already arrived.
function stopChat(): void {
  const st = focusedId ? chats.get(focusedId) : null;
  st?.controller?.abort();
}
async function runChatTurn(paperId: string, turn: ChatTurn): Promise<void> {
  const st = chatState(paperId);
  const log = $("chat-log");
  const wl = new Worklog(turn);
  st.streaming = true;
  st.controller = new AbortController();
  setChatSendMode(paperId, true);
  let answered = false;
  let streamError: unknown = null;
  let streamingAnswer: HTMLDivElement | null = null;
  // Deltas land far faster than the panel needs to repaint, so the raw markdown
  // accumulates in a buffer and the answer is re-rendered from it once per
  // frame. Re-rendering the whole buffer rather than appending text is what
  // lets a heading or list item take its shape the moment its line completes.
  let answerText = "";
  let paintPending = false;
  // Follow the newest text only while the reader is already at the bottom. If
  // they scrolled up to re-read something, streaming must not yank them back.
  const atBottom = (): boolean => log.scrollHeight - log.scrollTop - log.clientHeight < 40;
  const paintAnswer = (): void => {
    paintPending = false;
    if (!streamingAnswer) return;
    const follow = atBottom();
    streamingAnswer.innerHTML = renderMarkdown(answerText);
    if (follow) log.scrollTop = log.scrollHeight;
  };
  const schedulePaint = (): void => {
    if (paintPending) return;
    paintPending = true;
    requestAnimationFrame(paintAnswer);
  };
  const convId = turn.__conv || null;
  const body: JsonValue = convId
    ? { conversation_id: convId, message: turn.__msg || "" }
    : {
        paper_id: paperId,
        messages: st.messages.map((message) => ({ role: message.role, content: message.content })),
        top_k: 8,
      };
  try {
    await sseStream<unknown>(
      "/chat/stream",
      body,
      (event, value) => {
        const data = parseSseData(value);
        if (event === "status") stageStatus(wl, data);
        else if (event === "tool_start") {
          wl.status(
            (data.tool === "search_corpus" ? "searching the corpus for " : "searching this paper for ") +
              "“" +
              (data.query || "") +
              "”",
          );
        } else if (event === "tool_result") {
          const n = (data.items || []).length;
          const summary =
            data.summary ||
            (data.tool === "search_corpus"
              ? "searched the corpus for “" + (data.query || "") + "” — " + n + " papers"
              : "searched this paper for “" + (data.query || "") + "” — " + n + " passages");
          wl.step(summary, data.tool === "search_corpus" ? corpusDetail(data.items) : passageDetail(data.items));
        } else if (event === "answer_delta") {
          wl.status("drafting an answer");
          if (!streamingAnswer) {
            streamingAnswer = el<HTMLDivElement>('<div class="turn-a streaming"></div>');
            turn.appendChild(streamingAnswer);
          }
          answerText += data.text || "";
          schedulePaint();
        } else if (event === "answer") {
          if (typeof data.text !== "string") {
            // Malformed payload (api.js degrades unparseable JSON to {raw});
            // never present it as an empty successful answer.
            streamingAnswer?.remove();
            streamingAnswer = null;
            streamError = new Error("The server sent a malformed answer payload.");
          } else {
            // A final answer can arrive empty even though the stream closed
            // cleanly. Keep whatever the deltas already put on screen; if there
            // is nothing at all, leave `answered` false so the turn settles into
            // the inline error state below instead of an invisible bubble.
            const text = data.text.trim() ? data.text : answerText;
            if (!text.trim()) {
              streamingAnswer?.remove();
              streamingAnswer = null;
            } else {
              answered = true;
              if (!convId) st.messages.push({ role: "assistant", content: text });
              const follow = atBottom();
              // Settle the streamed text in place: same element, now re-rendered
              // with the citations resolved and its chips wired up.
              renderChatAnswer(turn, { text, citations: data.citations, sources: data.sources }, streamingAnswer);
              streamingAnswer = null;
              if (follow) log.scrollTop = log.scrollHeight;
            }
          }
        } else if (event === "error") {
          streamingAnswer?.remove();
          streamingAnswer = null;
          streamError = new Error(data.message || "The server reported an error.");
        }
      },
      st.controller.signal,
    );
  } catch (e) {
    streamError = e;
  }
  st.streaming = false;
  st.controller = null;
  // A stopped turn keeps whatever text arrived, but as settled prose: drop the
  // live class so its unresolved citation chips stop inviting a click.
  turn.querySelector(".turn-a.streaming")?.classList.remove("streaming");
  const followEnd = atBottom();
  setChatSendMode(paperId, false);
  if (answered && !streamError) {
    wl.done();
  } else if (convId && !answered && !turn.__retried && streamError instanceof ApiError && streamError.status === 404) {
    // This conversation was archived or deleted in another tab. Create a fresh
    // one and retry once without disabling persistence globally.
    wl.destroy();
    turn.__retried = true;
    st.conversationId = null;
    st.conversations = (st.conversations || []).filter((c) => c.id !== convId);
    turn.__conv = await ensureConversation(paperId);
    return runChatTurn(paperId, turn);
  } else if (
    convId &&
    !answered &&
    !turn.__retried &&
    streamError instanceof ApiError &&
    streamError.status === 400 &&
    streamError.message.includes("Persistent conversations require pi chat")
  ) {
    wl.destroy();
    turn.__retried = true;
    persistent = false;
    turn.__conv = null;
    st.conversationId = null;
    return runChatTurn(paperId, turn);
  } else {
    wl.fail();
    // A stop that landed after some prose needs no notice — the text is the
    // receipt. Every other ending, including a stop that beat the first token,
    // must leave the question with a visible state and a way to retry.
    const aborted = streamError instanceof DOMException && streamError.name === "AbortError";
    if (!aborted || !turn.querySelector(".turn-a")) {
      const msg = streamError ? friendlyStreamError(streamError) : "The model returned no answer.";
      chatError(turn, msg, () => runChatTurn(paperId, turn));
    }
  }
  if (followEnd) log.scrollTop = log.scrollHeight;
}
async function sendChat() {
  const input = $<HTMLTextAreaElement>("chat-input");
  const text = input.value.trim();
  if (!text || !focusedId) return;
  const paperId = focusedId;
  const st = chatState(paperId);
  if (st.streaming) {
    toast("An answer is still streaming — wait for it to finish.");
    return;
  }
  st.streaming = true;
  const empty = st.dom.querySelector(".chat-empty");
  if (empty) empty.remove();
  st.messages.push({ role: "user", content: text });
  const turn = el<ChatTurn>('<div class="turn"><div class="turn-q">' + esc(text) + "</div></div>");
  turn.__msg = text;
  st.dom.appendChild(turn);
  input.value = "";
  autosize(input);
  $<HTMLButtonElement>("chat-send").disabled = true;
  $("chat-clear").hidden = false;
  $("chat-log").scrollTop = $("chat-log").scrollHeight;
  try {
    turn.__conv = await ensureConversation(paperId);
    if (focusedId !== paperId) return;
    updateChatHeader(paperId);
    await runChatTurn(paperId, turn);
  } finally {
    if (!st.controller) {
      st.streaming = false;
      setChatSendMode(paperId, false);
    }
  }
}
function autosize(ta: HTMLTextAreaElement): void {
  ta.style.height = "auto";
  ta.style.height = Math.min(120, ta.scrollHeight) + "px";
}
// =====================================================================
// Overlays (narrow widths)
// =====================================================================
function toggleOverlay(id: string, btnId: string): void {
  const pane = $(id);
  const open = !pane.classList.contains("open");
  closeOverlays();
  if (open) {
    pane.classList.add("open");
    $(btnId).setAttribute("aria-expanded", "true");
    scrim.push(() => closeOverlays());
  }
}
// Closes any open narrow-width overlay and pops the scrim entry it pushed —
// so callers (focusPaper, the scrim itself) can't leave a stuck scrim.
function closeOverlays() {
  let closed = false;
  for (const [id, btn] of [
    ["library", "lib-toggle"],
    ["chat", "chat-toggle"],
  ]) {
    const pane = $(id);
    if (pane.classList.contains("open")) {
      pane.classList.remove("open");
      $(btn).setAttribute("aria-expanded", "false");
      closed = true;
    }
  }
  if (closed) scrim.pop();
}
export function overlaysOpen() {
  return $("library").classList.contains("open") || $("chat").classList.contains("open");
}
export { closeOverlays };
// =====================================================================
// Init / activate
// =====================================================================
export function openPaper(paperId: string): void {
  requestFocus(paperId);
}
export function init() {
  $<HTMLInputElement>("lib-search").addEventListener(
    "input",
    debounce(() => loadLibrary(libraryQuery()), 220),
  );
  document.querySelectorAll<HTMLElement>(".lib-sort button").forEach((button) => {
    button.addEventListener("click", () => {
      const sort = button.dataset.sort;
      if (sort === "added" || sort === "title" || sort === "published") changeLibrarySort(sort);
    });
  });
  updateSortButtons();
  const filterChanged = debounce(() => {
    updateFilterSummary();
    void loadLibrary(libraryQuery());
  }, 300);
  for (const id of ["lib-year-min", "lib-year-max"]) $(id).addEventListener("input", filterChanged);
  wireDropzone($("read-drop"), $("read-file"), $("read-upload-status"), (data: UploadResult) => {
    forgetHead("/papers/" + encodeURIComponent(data.paper_id) + "/pdf");
    libraryLoaded = true;
    loadLibrary(libraryQuery());
    // Route through requestFocus so an in-flight chat stream is confirmed or
    // aborted, never orphaned. Same-paper uploads just reload the fresh PDF.
    if (data.paper_id === focusedId) loadPdf(data.paper_id);
    else requestFocus(data.paper_id);
  });
  $("chat-form").addEventListener("submit", (e) => {
    e.preventDefault();
    sendChat();
  });
  // In stop mode the click must not reach the form, or the submit handler would
  // toast "still streaming" at the very reader who just asked it to stop.
  $("chat-send").addEventListener("click", (e) => {
    const st = focusedId ? chats.get(focusedId) : null;
    if (!st?.controller) return;
    e.preventDefault();
    stopChat();
  });
  $("chat-input").addEventListener("keydown", (e) => {
    if (e.key === "Escape" && focusedId && chats.get(focusedId)?.controller) {
      e.preventDefault();
      stopChat();
      return;
    }
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      // The button says Stop and Escape stops; Enter is simply not the gesture
      // here, so it does nothing rather than scolding.
      if (focusedId && chats.get(focusedId)?.streaming) return;
      sendChat();
    }
  });
  $("chat-input").addEventListener("input", (e) => {
    if (e.target instanceof HTMLTextAreaElement) autosize(e.target);
  });
  $("chat-clear").addEventListener("click", () => startNewConversation());
  $("chat-history").addEventListener("click", (e) => {
    e.stopPropagation();
    toggleHistoryMenu();
  });
  $("paper-edit-form").addEventListener("submit", (event) => {
    event.preventDefault();
    savePaperDetails();
  });
  $("paper-edit-close").addEventListener("click", () => closePaperEditor());
  $("paper-edit-cancel").addEventListener("click", () => closePaperEditor());
  document.addEventListener("click", (e) => {
    if (e.target instanceof Node && !$("chat-history-menu").hidden && !$("chat-history-wrap").contains(e.target))
      closeHistoryMenu();
    if (e.target instanceof Node && openPaperMenu && !openPaperMenu.parentElement?.contains(e.target)) closePaperMenu();
  });
  document.addEventListener("focusin", (e) => {
    if (e.target instanceof Node && openPaperMenu && !openPaperMenu.parentElement?.contains(e.target)) closePaperMenu();
  });
  $("zoom-in").addEventListener("click", () => rescale(currentScale * 1.2, false));
  $("zoom-out").addEventListener("click", () => rescale(currentScale / 1.2, false));
  $("zoom-fit").addEventListener("click", () => rescale(fitScale(), true));
  window.addEventListener(
    "resize",
    debounce(() => {
      if (pdfDoc && fitMode && !$("view-read").hidden) rescale(fitScale(), true);
    }, 250),
  );
  $("pdf-scroll").addEventListener(
    "scroll",
    debounce(() => {
      if (pdfDoc) $("page-ind").textContent = "p. " + currentPage() + " / " + pdfDoc.numPages;
    }, 80),
  );
  // Library toggle: overlay at narrow widths, collapse-in-place at wide.
  const narrowMq = window.matchMedia("(max-width: 1099px)");
  $("lib-toggle").addEventListener("click", () => {
    if (narrowMq.matches) {
      toggleOverlay("library", "lib-toggle");
      return;
    }
    const collapsed = $("view-read").classList.toggle("lib-collapsed");
    $("lib-toggle").setAttribute("aria-expanded", String(!collapsed));
    if (pdfDoc && fitMode) rescale(fitScale(), true);
  });
  const syncLibToggle = () => {
    $("lib-toggle").setAttribute(
      "aria-expanded",
      String(
        narrowMq.matches
          ? $("library").classList.contains("open")
          : !$("view-read").classList.contains("lib-collapsed"),
      ),
    );
  };
  syncLibToggle();
  narrowMq.addEventListener("change", syncLibToggle);
  $("chat-toggle").addEventListener("click", () => toggleOverlay("chat", "chat-toggle"));
  window.addEventListener("pagehide", flushPendingDeletesOnUnload);
}
let initialLibrary: Promise<PaperSummary[]> | null = null;
export function preloadLibrary(): Promise<PaperSummary[]> {
  initialLibrary ??= api<unknown>(libraryPath("")).then(parsePapers);
  return initialLibrary;
}
export function forgetPreloadedLibrary(): void {
  initialLibrary = null;
}

export async function activate() {
  if (libraryLoaded) return;
  libraryLoaded = true;
  const list = $("lib-list");
  showLibrarySkeleton();
  const token = ++libToken;
  let papers: PaperSummary[] = [];
  try {
    papers = await preloadLibrary();
  } catch (e) {
    forgetPreloadedLibrary();
    if (token !== libToken) return;
    libraryError(list, e);
    return;
  }
  forgetPreloadedLibrary();
  if (token === libToken) renderLibrary(papers);
  let remembered = null;
  try {
    remembered = localStorage.getItem("sciquery.read.paper");
  } catch {
    /* ignore */
  }
  const initial = papers.find((p) => p.paper_id === remembered) || papers[0];
  if (initial) focusPaper(initial.paper_id, initial);
  else {
    readerState(
      '<span class="big">Nothing to read yet.</span>' +
        "<p>Add a PDF from the library panel, or grow the corpus from the Ask view.</p>",
    );
  }
}
