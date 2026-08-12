import pdfWorkerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import type { JsonValue, PaperSummary, UploadResult } from "./types.js";

// Read — the flagship view. Library sidebar, PDF.js viewer with a text
// layer, and a per-paper streaming chat whose worklog narrates every tool
// call. Citation chips are green when they jump inside the focused PDF and
// blue when they point at another corpus paper.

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
type LibrarySort = "added" | "title" | "published";
type SortDirection = "asc" | "desc";
type ReadingStatus = "unread" | "reading" | "read";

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

import { api, forgetHead, headOk } from "./api.js";
import { on } from "./bus.js";
import type { ChatPanel, Citation } from "./chatpanel.js";
import { $, authorsLine, busyLine, debounce, el, esc, num, scrim, skeleton, statusLine, toast } from "./dom.js";
import { flashQuote, focusHighlights, forgetHighlights, initHighlights, paintPageHighlights } from "./highlights.js";
import { errorMessage, parsePaper, parsePapers, record } from "./parse.js";
import { buildLinkLayer, type LinkTarget } from "./pdflinks.js";
import { wireDropzone } from "./upload.js";

// A chunk that fails to load (offline, or a stale build hash) would otherwise
// make the chip a dead click with no explanation.
const openPaperDrawer = (paperId: string): void => {
  void import("./drawer.js")
    .then((m) => m.openPaperDrawer(paperId))
    .catch(() => toast("Could not open the paper details — reload the page and try again."));
};

// The per-paper scope of the shared chat panel: the transcript is keyed by
// paper, a citation is "local" when it lands in the PDF on screen, and the
// stateless {paper_id, messages[]} form is still available on older backends.
const inFocusedPaper = (cit: Citation): boolean => !cit.paper_id || cit.paper_id === pdfPaperId;
// The panel is a thousand lines of transcript machinery that the first paint
// never needs, so it lives in its own chunk. `paperChat` is the resolved
// instance for the call sites that mean "if there is a panel" (a deleted paper
// has nothing to forget, an unbuilt panel has no stream to abort); everything
// that actually needs the panel goes through withPaperChat.
const narrowMq = window.matchMedia("(max-width: 1099px)");
let paperChat: ChatPanel | null = null;
let paperChatLoad: Promise<ChatPanel> | null = null;
function loadPaperChat(): Promise<ChatPanel> {
  paperChatLoad ??= import("./chatpanel.js")
    .then((m) => {
      const panel = new m.ChatPanel({
        ids: {
          log: "chat-log",
          form: "chat-form",
          input: "chat-input",
          send: "chat-send",
          clear: "chat-clear",
          history: "chat-history",
          historyMenu: "chat-history-menu",
          historyWrap: "chat-history-wrap",
        },
        emptyHtml:
          'A conversation scoped to this paper.<span class="hint">Ask about methods, results, limitations…</span>',
        paperIdFor: (key) => key,
        statelessFallback: true,
        turnContextFor: () => ({ current_page: currentPage() }),
        localToolLabel: "searching this paper for ",
        isLocal: inFocusedPaper,
        openCitation: (cit) => {
          if (inFocusedPaper(cit)) {
            if (cit.page_start) revealCitation(cit.page_start, cit.quote);
          } else if (cit.paper_id) openPaperDrawer(cit.paper_id);
        },
        openPassage: (cit) => {
          if (cit.page_start) jumpToPage(cit.page_start);
        },
        openPaper: (paperId) => requestFocus(paperId),
      });
      panel.init();
      paperChat = panel;
      return panel;
    })
    .catch((error: unknown) => {
      paperChatLoad = null; // a later gesture gets a fresh attempt
      throw error;
    });
  return paperChatLoad;
}
// Ordered: queued callbacks run in the order they were asked for, so a fast
// paper swap still shows and hydrates in sequence.
const withPaperChat = (run: (panel: ChatPanel) => void): void => {
  void loadPaperChat().then(run, () => toast("Could not load the chat panel — reload the page and try again."));
};
// Once the reader is idle, fetch and wire the panel so the first question does
// not wait on a network hop. Failure is silent here — nobody asked for anything
// yet, and the next real gesture retries and says so.
function warmPaperChat(): void {
  const warm = () => void loadPaperChat().catch(() => {});
  if (typeof requestIdleCallback === "function") requestIdleCallback(warm, { timeout: 2000 });
  else setTimeout(warm, 500);
}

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
// =====================================================================
// Reading state
// =====================================================================
// Reader-owned, not source metadata: the server carries `reading_status` and
// `last_page` on every paper payload, parsePaper drops both, and they are kept
// here instead — one cache the library marker, the ⋮ menu and the resume
// prompt all read from, so none of them waits on a request.
interface ReadingState {
  status: ReadingStatus;
  lastPage: number | null;
}
const readingStates = new Map<string, ReadingState>();
const READING_WORD: Record<ReadingStatus, string> = { unread: "Unread", reading: "Reading", read: "Read" };
function isReadingStatus(value: unknown): value is ReadingStatus {
  return value === "unread" || value === "reading" || value === "read";
}
// One chain of pending writes per paper, and a clock the finished ones tick.
const readingWrites = new Map<string, Promise<unknown>>();
let readingWriteClock = 0;
const readingWritten = new Map<string, number>();
// A response carries the reading state the server held when it answered, so it
// is only news for papers the reader has not written since the request went out:
// absorbing it for the rest would put a status back that the reader just
// changed. `issuedAt` is the write clock read at that moment; a paper is skipped
// when a local write has landed for it since, or is still on its way.
function absorbReadingState(value: unknown, issuedAt: number): void {
  for (const entry of Array.isArray(value) ? value : [value]) {
    const item = record(entry);
    if (!item || typeof item.paper_id !== "string") continue;
    if (readingWrites.has(item.paper_id) || (readingWritten.get(item.paper_id) ?? 0) > issuedAt) continue;
    readingStates.set(item.paper_id, {
      status: isReadingStatus(item.reading_status) ? item.reading_status : "unread",
      lastPage: typeof item.last_page === "number" ? item.last_page : null,
    });
  }
}
function readingOf(paperId: string): ReadingState {
  return readingStates.get(paperId) ?? { status: "unread", lastPage: null };
}
const readToggleLabel = (status: ReadingStatus): string => (status === "read" ? "Mark as unread" : "Mark as read");
// Reading state never joins the metadata editor's dirty-field body — it travels
// on its own PATCH carrying only what moved, so an automatic "now reading" can
// never freeze a metadata field against future enrichment. Fire-and-forget as
// far as the reader is concerned: the cache and the row move first, and a failed
// request costs nothing worth a toast. The writes for one paper are chained,
// though — mark read then unread quickly and whichever commits last is what the
// record keeps, so they have to reach the server in the order they were made.
function patchReading(paperId: string, patch: Partial<ReadingState>): void {
  const current = readingOf(paperId);
  const next: ReadingState = { ...current, ...patch };
  const body: Record<string, JsonValue> = {};
  if (next.status !== current.status) body.reading_status = next.status;
  if (next.lastPage !== current.lastPage) body.last_page = next.lastPage;
  if (!Object.keys(body).length) return;
  readingStates.set(paperId, next);
  markReading(paperId);
  const write = () => api("/papers/" + encodeURIComponent(paperId), { method: "PATCH", body }).catch(() => {});
  const pending = readingWrites.get(paperId);
  // Nothing in flight for this paper: the gesture goes out on the spot, and only
  // a second one inside the first's flight has to wait its turn.
  const queued = pending ? pending.then(write) : write();
  readingWrites.set(paperId, queued);
  void queued.then(() => {
    readingWritten.set(paperId, ++readingWriteClock);
    if (readingWrites.get(paperId) === queued) readingWrites.delete(paperId);
  });
}
// Repaints the one row that changed rather than reloading the list: a reload
// during the undo window would have to re-filter pending deletes, and the
// gesture that moved the state is far too small to earn that.
function markReading(paperId: string): void {
  const item = libraryItem(paperId);
  if (!item) return;
  const status = readingOf(paperId).status;
  // Under a reading filter the row has just stopped being one of the matches, so
  // it leaves the list the way a deleted row leaves it — repainting it in place
  // would list it under a filter it no longer answers to.
  const filter = libraryReading();
  if (filter && filter !== status) {
    libraryRow(paperId)?.remove();
    updateLibraryCount();
    return;
  }
  item.dataset.reading = status;
  const word = item.querySelector(".li-reading");
  if (word) word.textContent = READING_WORD[status];
  const toggle = item.parentElement?.querySelector<HTMLButtonElement>(".paper-read-toggle");
  if (toggle) toggle.textContent = readToggleLabel(status);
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
// The list endpoint is paged, not capped: a short page is the end of the corpus.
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
function libraryReading(): string {
  return $<HTMLSelectElement>("lib-reading").value;
}
function libraryFiltered(): boolean {
  const years = libraryYears();
  return !!libraryQuery() || !!libraryReading() || years.min !== null || years.max !== null;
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
  const reading = libraryReading();
  if (reading) params.set("reading_status", reading);
  return "/papers?" + params.toString();
}
// Says whether the list is everything, so a round 50 is never read as a total.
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
function libraryYearRange(): string {
  const years = libraryYears();
  return years.min !== null || years.max !== null ? (years.min ?? "…") + "–" + (years.max ?? "…") : "";
}
// The fold stays shut once a filter is set unless it says so on its summary.
function updateFilterSummary(): void {
  $("lib-filters-active").textContent = [libraryYearRange(), libraryReading()].filter(Boolean).join(" · ");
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
  const readAt = readingWriteClock;
  try {
    const listed = await api<unknown>(libraryPath(query));
    const papers = parsePapers(listed);
    if (token !== libToken) return;
    absorbReadingState(listed, readAt);
    renderLibrary(papers, query);
  } catch (e) {
    if (token !== libToken) return;
    libraryError(list, e);
  }
}
function libraryError(list: HTMLElement, e: unknown): void {
  list.removeAttribute("aria-busy");
  list.innerHTML = "";
  list.appendChild(el('<div class="lib-empty">Could not load the library. ' + esc(errorMessage(e)) + "</div>"));
}
// Rows of title + sub, enough of them to fill the panel.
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
// An empty list names the filters that emptied it, so it is never mistaken for
// an empty corpus.
export function libraryEmptyLine(query: string, range: string, reading: string): string {
  const bits = [query ? "“" + query + "”" : "", range ? "the years " + range : ""].filter(Boolean);
  if (bits.length) return "No papers" + (reading ? " marked " + reading : "") + " match " + bits.join(" in ") + ".";
  if (reading) return "No papers are marked " + reading + ".";
  return "The library is empty. Add a PDF below, or grow the corpus from the Ask view.";
}
function libraryEmptyMessage(query?: string): string {
  return esc(libraryEmptyLine(query || "", libraryYearRange(), libraryReading()));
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
    list.appendChild(el('<div class="lib-empty">' + libraryEmptyMessage(query) + "</div>"));
    updateLibraryCount();
    return;
  }
  appendLibrary(papers);
}
function appendLibrary(papers: PaperSummary[]): void {
  const list = $("lib-list");
  for (const p of papers) {
    const row = el('<div class="lib-item-wrap" role="listitem"></div>');
    const reading = readingOf(p.paper_id).status;
    const item = el(
      '<button type="button" class="lib-item" data-reading="' +
        reading +
        '">' +
        '<span class="li-title">' +
        esc(p.title || p.paper_id) +
        "</span>" +
        '<span class="li-sub">' +
        esc([authorsLine(p.authors, 1), p.year].filter(Boolean).join(" · ") || p.paper_id) +
        // The gutter mark and the muted title are the visual half of this; the
        // word is the half a screen reader gets.
        '<span class="visually-hidden li-reading">' +
        READING_WORD[reading] +
        "</span></span></button>",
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
        '<button type="button" class="paper-read-toggle" role="menuitem">' +
        readToggleLabel(reading) +
        "</button>" +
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
    menu.querySelector<HTMLButtonElement>(".paper-read-toggle")?.addEventListener("click", () => {
      closePaperMenu(true);
      const next: ReadingStatus = readingOf(p.paper_id).status === "read" ? "unread" : "read";
      patchReading(p.paper_id, { status: next });
      toast(next === "read" ? "Marked as read." : "Marked as unread.");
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
// A failed page leaves the list intact, with a retry in the row that asked for it.
async function loadMoreLibrary(): Promise<void> {
  if (libraryMoreBusy || libraryComplete) return;
  libraryMoreBusy = true;
  const token = libToken;
  const row = $("lib-list").querySelector<HTMLElement>(".lib-more-row");
  if (row) row.innerHTML = busyLine("loading more…");
  const readAt = readingWriteClock;
  try {
    const listed = await api<unknown>(libraryPath(libraryQuery(), libraryOffset));
    const papers = parsePapers(listed);
    if (token !== libToken) return;
    absorbReadingState(listed, readAt);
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
// Re-fetching changes fields in a record the reader is not looking at, so the
// outcome is reported as a diff of what actually moved rather than a bare "done".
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
export function fieldSummary(fields: string[]): string {
  const rest = fields.length - 2;
  return fields.slice(0, 2).join(", ") + (rest > 0 ? ", +" + rest + " field" + (rest === 1 ? "" : "s") : "");
}
export function enrichSummary(before: PaperSummary, after: PaperSummary): string {
  const changed = changedFields(before, after);
  return changed.length ? "Updated " + fieldSummary(changed) + "." : "No changes found.";
}
// Runs with the menu left open and the item disabled, so the wait has a home.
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
// API once the undo window closes; Undo simply never fires the request.
const UNDO_MS = 6000;
const pendingDeletes = new Map<string, ReturnType<typeof setTimeout>>();
function libraryQuery(): string {
  return $<HTMLInputElement>("lib-search").value.trim();
}
function libraryItem(paperId: string): HTMLElement | null {
  return (
    Array.from($("lib-list").querySelectorAll<HTMLElement>(".lib-item")).find(
      (candidate) => candidate.dataset.paperId === paperId,
    ) ?? null
  );
}
function libraryRow(paperId: string): HTMLElement | null {
  return libraryItem(paperId)?.closest(".lib-item-wrap") ?? null;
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
  paperChat?.forget(paperId);
  outlines.delete(paperId);
  forgetHighlights(paperId);
  readingStates.delete(paperId);
  readingWritten.delete(paperId);
  if (focusedId !== paperId) return;
  focusedId = null;
  setOutlineOpen(false);
  $("outline-toggle").hidden = true;
  focusHighlights(null);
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
  // Switching mid-stream stops the stream rather than asking: the partial answer
  // settles into the transcript, so nothing is lost.
  if (focusedId && paperChat?.abortStream(focusedId)) toast("Stopped the previous answer.");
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
  // The list carries reading state for every row it drew; a paper reached from
  // anywhere else (a drawer, the graph, a fresh upload) has none, and guessing
  // "unread" there would restart a paper that was already finished.
  const readAt = readingWriteClock;
  const detail: Promise<unknown> | null =
    !meta || !meta.title || !readingStates.has(paperId)
      ? api("/papers/" + encodeURIComponent(paperId)).catch(() => null)
      : null;
  void detail?.then((value: unknown) => {
    absorbReadingState(value, readAt);
    const p = parsePaper(value);
    if (p && focusedId === paperId) title.textContent = p.title || paperId;
  });
  withPaperChat((panel) => {
    panel.show(paperId);
    void panel.hydrate(paperId);
  });
  focusOutline(paperId);
  focusHighlights(paperId);
  await loadPdf(paperId);
  await detail;
  if (focusedId === paperId) beginReading(paperId);
}
// Opening a paper is the gesture that starts it. The resume offer only exists
// where it can be acted on — the pages have to be built for a jump to land.
function beginReading(paperId: string): void {
  const state = readingOf(paperId);
  if (state.status === "unread") patchReading(paperId, { status: "reading" });
  const page = state.lastPage;
  if (!page || page <= 1 || !pageWrappers.length) return;
  jumpToPage(page);
  toast("Picked up at page " + page + ".", {
    label: "Start from the beginning",
    run: () => {
      jumpToPage(1);
      patchReading(paperId, { lastPage: 1 });
    },
  });
}
// Where the reader got to, recorded a beat after they stop moving — scrolling
// past forty pages is one position, not forty. The paper and the page are read
// when the scroll happens, not when the write fires: a switch inside the window
// drops the write rather than stamping the outgoing paper's page onto the
// incoming one, which would clobber its own stored resume point.
const writeLastPage = debounce((paperId: string, page: number) => {
  if (paperId === pdfPaperId) patchReading(paperId, { lastPage: page });
}, 2000);
function rememberPage(): void {
  if (pdfPaperId && pdfDoc) writeLastPage(pdfPaperId, currentPage());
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
// The page keeps its slot in the scroll and offers to try again.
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
    // Marks are anchored to spans in the layer that just landed, so they are
    // painted here and thrown away with it on the next zoom.
    paintPageHighlights(wrapper);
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
    // Hitboxes, selection rects and highlight marks do not survive a stretch,
    // so drop them now; renderPage rebuilds all three at the new scale.
    wrapper.querySelector(".linkLayer")?.remove();
    wrapper.querySelector(".textLayer")?.remove();
    wrapper.querySelector(".highlightLayer")?.remove();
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
function revealCitation(page: number, quote?: string): void {
  jumpToPage(page);
  if (!quote) return;
  const wrapper = pageWrappers[Math.min(Math.max(1, page), pageWrappers.length) - 1];
  let attempts = 0;
  const paint = (): void => {
    if (pdfPaperId !== focusedId) return;
    if (wrapper?.querySelector(".textLayer")) flashQuote(wrapper, quote);
    else if (++attempts < 40) window.setTimeout(paint, 50);
  };
  paint();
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
// Section outline
// =====================================================================
// The chunk list read as a table of contents: consecutive chunks sharing a
// section are one entry, and the entry's page is the first one it covers.
export interface OutlineEntry {
  name: string;
  page: number | null;
  unlabeled: boolean;
}
function sectionName(item: Record<string, unknown>): string | null {
  const raw = item.section_name ?? item.section;
  const name = typeof raw === "string" ? raw.trim() : "";
  return name || null;
}
export function outlineSections(value: unknown): OutlineEntry[] {
  const entries: OutlineEntry[] = [];
  let group: string | null | undefined;
  for (const raw of Array.isArray(value) ? value : []) {
    const item = record(raw);
    if (!item) continue;
    const name = sectionName(item);
    const page = typeof item.page_start === "number" ? item.page_start : null;
    const last = entries[entries.length - 1];
    // Same section as the chunk before it: the entry already exists, and only
    // borrows a page if the chunk that opened it had none.
    if (last && name === group) {
      last.page ??= page;
      continue;
    }
    group = name;
    // Unlabeled chunks are usually the title block and abstract the section
    // detector could not name; later ones are gaps in it.
    entries.push({ name: name ?? (entries.length ? "unlabeled" : "front matter"), page, unlabeled: name === null });
  }
  return entries;
}
const outlines = new Map<string, OutlineEntry[]>();
let outlineOpen = false;
let outlineToken = 0; // drops a fetch whose paper is no longer focused
function renderOutline(entries: OutlineEntry[]): void {
  const body = $("outline-body");
  body.innerHTML = "";
  if (!entries.length) {
    body.appendChild(el('<div class="state-quiet">No sections were detected in this paper.</div>'));
    return;
  }
  for (const entry of entries) {
    const row = el<HTMLButtonElement>(
      '<button type="button" class="outline-row"' +
        (entry.unlabeled ? ' data-unlabeled="true"' : "") +
        '><span class="ol-name">' +
        esc(entry.name) +
        '</span><span class="ol-page mono">' +
        (entry.page === null ? "" : entry.page) +
        "</span></button>",
    );
    const page = entry.page;
    if (page === null) row.disabled = true;
    else row.addEventListener("click", () => jumpToPage(page));
    body.appendChild(row);
  }
}
async function loadOutline(paperId: string): Promise<void> {
  const cached = outlines.get(paperId);
  if (cached) {
    renderOutline(cached);
    return;
  }
  const token = ++outlineToken;
  const body = $("outline-body");
  body.innerHTML = busyLine("reading the sections…");
  try {
    const entries = outlineSections(await api<unknown>("/papers/" + encodeURIComponent(paperId) + "/chunks"));
    if (token !== outlineToken) return;
    outlines.set(paperId, entries);
    renderOutline(entries);
  } catch (error) {
    if (token !== outlineToken) return;
    body.innerHTML = '<div class="state-quiet">Could not load the outline. ' + esc(errorMessage(error)) + "</div>";
  }
}
// Off by default and per-session, not per-paper: a reader who wants the
// structure of one paper usually wants it for the next one too. Opening it
// narrows the viewer, so a fitted page is refitted to what is left.
function setOutlineOpen(open: boolean): void {
  outlineOpen = open;
  $("outline").hidden = !open;
  $("outline-toggle").setAttribute("aria-expanded", String(open));
  if (open && focusedId) void loadOutline(focusedId);
  if (pdfDoc && fitMode) rescale(fitScale(), true);
}
function focusOutline(paperId: string): void {
  outlineToken += 1;
  $("outline-toggle").hidden = false;
  if (outlineOpen) void loadOutline(paperId);
  else $("outline-body").innerHTML = "";
}
function forgetOutline(paperId: string): void {
  outlines.delete(paperId);
  if (outlineOpen && focusedId === paperId) void loadOutline(paperId);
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

function initPaneResizers(): void {
  const view = $<HTMLElement>("view-read");
  const limits = { library: [220, 520], chat: [300, 720] } as const;
  for (const handle of view.querySelectorAll<HTMLElement>(".pane-resizer")) {
    const side = handle.dataset.resize as keyof typeof limits;
    const property = `--${side}-width`;
    const resize = (width: number): void => {
      const [min, max] = limits[side];
      view.style.setProperty(property, `${Math.min(max, Math.max(min, width))}px`);
      if (pdfDoc && fitMode) rescale(fitScale(), true);
    };
    handle.addEventListener("pointerdown", (event) => {
      if (narrowMq.matches) return;
      handle.setPointerCapture(event.pointerId);
      handle.classList.add("dragging");
      const move = (next: PointerEvent): void =>
        resize(
          side === "library"
            ? next.clientX - view.getBoundingClientRect().left
            : view.getBoundingClientRect().right - next.clientX,
        );
      const stop = (): void => {
        handle.classList.remove("dragging");
        handle.removeEventListener("pointermove", move);
      };
      handle.addEventListener("pointermove", move);
      handle.addEventListener("pointerup", stop, { once: true });
      handle.addEventListener("pointercancel", stop, { once: true });
    });
    handle.addEventListener("keydown", (event) => {
      if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
      event.preventDefault();
      const current = Number.parseFloat(getComputedStyle(view).getPropertyValue(property));
      const direction = event.key === "ArrowRight" ? 1 : -1;
      resize(current + direction * (side === "library" ? 10 : -10));
    });
  }
}

export function init() {
  initPaneResizers();
  on("library-changed", () => {
    forgetPreloadedLibrary();
    if (libraryLoaded) void loadLibrary(libraryQuery());
  });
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
  $("lib-reading").addEventListener("change", filterChanged);
  wireDropzone($("read-drop"), $("read-file"), $("read-upload-status"), (data: UploadResult) => {
    forgetHead("/papers/" + encodeURIComponent(data.paper_id) + "/pdf");
    // Re-ingesting rewrites the chunks the outline was built from, and moves the
    // text every highlight is anchored in.
    forgetOutline(data.paper_id);
    forgetHighlights(data.paper_id);
    libraryLoaded = true;
    loadLibrary(libraryQuery());
    // Route through requestFocus so an in-flight chat stream is confirmed or
    // aborted, never orphaned. Same-paper uploads just reload the fresh PDF.
    if (data.paper_id === focusedId) loadPdf(data.paper_id);
    else requestFocus(data.paper_id);
  });
  warmPaperChat();
  $("paper-edit-form").addEventListener("submit", (event) => {
    event.preventDefault();
    savePaperDetails();
  });
  $("paper-edit-close").addEventListener("click", () => closePaperEditor());
  $("paper-edit-cancel").addEventListener("click", () => closePaperEditor());
  document.addEventListener("click", (e) => {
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
  $("pdf-scroll").addEventListener("scroll", rememberPage);
  $("outline-toggle").addEventListener("click", () => setOutlineOpen(!outlineOpen));
  $("outline-close").addEventListener("click", () => {
    setOutlineOpen(false);
    $("outline-toggle").focus();
  });
  // The highlights pane sits beside the outline and behaves like it: in flow,
  // so opening it refits a fitted page rather than covering it.
  initHighlights({
    jumpToPage,
    refit: () => {
      if (pdfDoc && fitMode) rescale(fitScale(), true);
    },
    viewerPaper: () => pdfPaperId,
  });
  // Library toggle: overlay at narrow widths, collapse-in-place at wide.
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
  $("chat-toggle").addEventListener("click", () => {
    withPaperChat(() => {}); // opening the panel is reason enough to have one
    toggleOverlay("chat", "chat-toggle");
  });
  window.addEventListener("pagehide", flushPendingDeletesOnUnload);
}
let initialLibrary: Promise<PaperSummary[]> | null = null;
export function preloadLibrary(): Promise<PaperSummary[]> {
  const readAt = readingWriteClock;
  initialLibrary ??= api<unknown>(libraryPath("")).then((listed) => {
    absorbReadingState(listed, readAt);
    return parsePapers(listed);
  });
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
