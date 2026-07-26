// Highlights (F13) — tagged passages that live *beside* the PDF, never inside
// it. The stored blob is content-addressed and immutable, so an annotation is
// anchored by the text it quotes plus a little of the text on either side, and
// relocated by searching the rendered text layer. A quote that can no longer be
// found (a re-parse, a replaced file) is orphaned: still listed, simply not
// painted, and never an error.

import { api } from "./api.js";
import { $, busyLine, el, esc, toast } from "./dom.js";
import { errorMessage, record } from "./parse.js";

export const HIGHLIGHT_TAGS = ["claim", "method", "result", "question", "todo"] as const;
export type HighlightTag = (typeof HIGHLIGHT_TAGS)[number];

export interface Highlight {
  id: string;
  page: number;
  quote: string;
  prefix: string | null;
  suffix: string | null;
  tag: HighlightTag;
}

// What a fresh selection contributes: everything the server needs except the tag.
export interface HighlightAnchor {
  page: number;
  quote: string;
  prefix: string;
  suffix: string;
}

// Long enough to separate two occurrences of the same sentence, short enough
// that the anchor never becomes a second copy of the passage. Matches the
// server's cap.
const CONTEXT_CHARS = 32;

function isTag(value: unknown): value is HighlightTag {
  return typeof value === "string" && (HIGHLIGHT_TAGS as readonly string[]).includes(value);
}
const optional = (value: unknown): string | null => (typeof value === "string" ? value : null);

export function parseHighlight(value: unknown): Highlight | null {
  const item = record(value);
  if (!item || typeof item.id !== "string" || typeof item.quote !== "string" || !isTag(item.tag)) return null;
  if (typeof item.page !== "number" || !Number.isInteger(item.page) || item.page < 1) return null;
  return {
    id: item.id,
    page: item.page,
    quote: item.quote,
    prefix: optional(item.prefix),
    suffix: optional(item.suffix),
    tag: item.tag,
  };
}
export function parseHighlights(value: unknown): Highlight[] {
  return Array.isArray(value) ? value.map(parseHighlight).filter((h): h is Highlight => h !== null) : [];
}

// =====================================================================
// Anchoring: the page's text, and where a quote sits in it
// =====================================================================
// One page's text layer read as a single normalized string, with every
// character still pointing back at the DOM position it came from. Creating an
// anchor and finding one again both go through this, so a quote written here
// always matches itself later — whatever pdf.js decided to do with spaces.
export interface TextIndex {
  text: string; // whitespace-collapsed page text
  nodes: Text[]; // the layer's text nodes, in document order
  ord: number[]; // per character: which node it came from
  off: number[]; // per character: its offset inside that node
}

const SPACE = /\s/;
const collapse = (value: string): string => value.replace(/\s+/g, " ");
export const normalizeQuote = (value: string): string => collapse(value).trim();

export function buildTextIndex(layer: Element): TextIndex {
  const nodes: Text[] = [];
  const walker = document.createTreeWalker(layer, NodeFilter.SHOW_TEXT);
  for (let node = walker.nextNode(); node !== null; node = walker.nextNode()) nodes.push(node as Text);
  const index: TextIndex = { text: "", nodes, ord: [], off: [] };
  const push = (ord: number, off: number, char: string): void => {
    index.text += char;
    index.ord.push(ord);
    index.off.push(off);
  };
  for (let n = 0; n < nodes.length; n++) {
    const data = nodes[n].data;
    // pdf.js emits one span per text item and leaves the spacing to layout, so
    // the seam between two items reads as a word break unless one side already
    // supplies the space. The synthetic space is charged to the end of the
    // previous node, which keeps positions strictly increasing.
    if (index.text && !index.text.endsWith(" ") && data && !SPACE.test(data[0])) {
      push(n - 1, nodes[n - 1].data.length, " ");
    }
    for (let i = 0; i < data.length; i++) {
      const char = data[i];
      if (!SPACE.test(char)) push(n, i, char);
      else if (index.text && !index.text.endsWith(" ")) push(n, i, " ");
    }
  }
  return index;
}

// The first text node inside or after `node`; `nodes.length` when there is none.
function nodeAtOrAfter(index: TextIndex, node: Node, skipSubtree: boolean): number {
  for (let i = 0; i < index.nodes.length; i++) {
    const relation = node.compareDocumentPosition(index.nodes[i]);
    const inside = (relation & Node.DOCUMENT_POSITION_CONTAINED_BY) !== 0;
    if (relation & Node.DOCUMENT_POSITION_FOLLOWING && !(skipSubtree && inside)) return i;
  }
  return index.nodes.length;
}

// A range boundary as a position in the normalized text: the first character at
// or after it. A drag selection lands in text nodes; an element boundary is
// resolved through the child it points at.
function pointAt(index: TextIndex, container: Node, offset: number): number {
  let ord: number;
  let off = 0;
  if (container.nodeType === Node.TEXT_NODE) {
    ord = index.nodes.indexOf(container as Text);
    if (ord < 0) return index.text.length;
    off = offset;
  } else {
    const child = container.childNodes[offset] ?? null;
    ord = child ? nodeAtOrAfter(index, child, false) : nodeAtOrAfter(index, container, true);
  }
  for (let i = 0; i < index.ord.length; i++) {
    if (index.ord[i] > ord || (index.ord[i] === ord && index.off[i] >= off)) return i;
  }
  return index.text.length;
}

// The anchor for a live selection inside one page's text layer.
export function anchorFromRange(pageEl: HTMLElement, range: Range): HighlightAnchor | null {
  const layer = pageEl.querySelector(".textLayer");
  const page = Number(pageEl.dataset.page);
  if (!layer || !Number.isInteger(page) || page < 1) return null;
  const index = buildTextIndex(layer);
  let start = pointAt(index, range.startContainer, range.startOffset);
  let end = pointAt(index, range.endContainer, range.endOffset);
  while (start < end && index.text[start] === " ") start += 1;
  while (end > start && index.text[end - 1] === " ") end -= 1;
  const quote = index.text.slice(start, end);
  if (!quote) return null;
  return {
    page,
    quote,
    // Kept un-trimmed: the space that separates the context from the quote is
    // part of what makes one occurrence recognisable.
    prefix: index.text.slice(Math.max(0, start - CONTEXT_CHARS), start),
    suffix: index.text.slice(end, end + CONTEXT_CHARS),
  };
}

function tailMatch(before: string, prefix: string): number {
  const max = Math.min(before.length, prefix.length);
  let n = 0;
  while (n < max && before[before.length - 1 - n] === prefix[prefix.length - 1 - n]) n += 1;
  return n;
}
function headMatch(after: string, suffix: string): number {
  const max = Math.min(after.length, suffix.length);
  let n = 0;
  while (n < max && after[n] === suffix[n]) n += 1;
  return n;
}

// Where a stored quote sits in a page's normalized text, or -1 for a quote this
// page no longer contains. prefix/suffix never decide whether a quote is found,
// only which occurrence of it is meant.
export function locateQuote(text: string, quote: string, prefix?: string | null, suffix?: string | null): number {
  const needle = normalizeQuote(quote);
  if (!needle) return -1;
  const hits: number[] = [];
  for (let at = text.indexOf(needle); at >= 0; at = text.indexOf(needle, at + 1)) hits.push(at);
  if (hits.length < 2) return hits.length ? hits[0] : -1;
  const before = collapse(prefix ?? "");
  const after = collapse(suffix ?? "");
  let best = hits[0];
  let bestScore = -1;
  for (const at of hits) {
    const score = tailMatch(text.slice(0, at), before) + headMatch(text.slice(at + needle.length), after);
    if (score > bestScore) {
      bestScore = score;
      best = at;
    }
  }
  return best;
}

// =====================================================================
// Painting
// =====================================================================
function charRange(index: TextIndex, from: number, to: number): Range | null {
  if (from < 0 || to > index.ord.length || to <= from) return null;
  const last = index.nodes[index.ord[to - 1]];
  const range = document.createRange();
  range.setStart(index.nodes[index.ord[from]], index.off[from]);
  range.setEnd(last, Math.min(index.off[to - 1] + 1, last.data.length));
  return range;
}

function markFor(index: TextIndex, layer: Element, highlight: Highlight, at: number): HTMLElement {
  const mark = document.createElement("div");
  mark.className = "hl-mark";
  mark.dataset.hl = highlight.id;
  mark.dataset.tag = highlight.tag;
  const range = charRange(index, at, at + normalizeQuote(highlight.quote).length);
  // One box per line the quote spans, measured off the text layer's own origin
  // so the marks land at whatever scale the page is currently rendered at.
  const rects = range && typeof range.getClientRects === "function" ? Array.from(range.getClientRects()) : [];
  const origin = layer.getBoundingClientRect();
  for (const rect of rects) {
    if (rect.width <= 0 || rect.height <= 0) continue;
    const box = document.createElement("span");
    box.className = "hl-rect";
    box.style.left = Math.round(rect.left - origin.left) + "px";
    box.style.top = Math.round(rect.top - origin.top) + "px";
    box.style.width = Math.round(rect.width) + "px";
    box.style.height = Math.round(rect.height) + "px";
    mark.appendChild(box);
  }
  return mark;
}

// Repaint one page from scratch. Rebuilt rather than moved: the text layer is
// thrown away and re-rendered on every zoom, so a surviving mark would sit at
// the old scale.
export function paintPage(pageEl: HTMLElement, highlights: Highlight[]): string[] {
  pageEl.querySelector(".highlightLayer")?.remove();
  const layer = pageEl.querySelector(".textLayer");
  const page = Number(pageEl.dataset.page);
  const wanted = highlights.filter((highlight) => highlight.page === page);
  if (!layer || !wanted.length) return [];
  const index = buildTextIndex(layer);
  const marks = document.createElement("div");
  marks.className = "highlightLayer";
  const found: string[] = [];
  for (const highlight of wanted) {
    const at = locateQuote(index.text, highlight.quote, highlight.prefix, highlight.suffix);
    setLocated(highlight.id, at >= 0);
    if (at < 0) continue;
    found.push(highlight.id);
    marks.appendChild(markFor(index, layer, highlight, at));
  }
  if (marks.childElementCount) pageEl.appendChild(marks);
  return found;
}

// =====================================================================
// Reader state
// =====================================================================
export interface HighlightHooks {
  jumpToPage(page: number): void;
  // Opening the pane narrows the viewer, so a fitted page has to refit.
  refit(): void;
}
let hooks: HighlightHooks = { jumpToPage: () => {}, refit: () => {} };
const cache = new Map<string, Highlight[]>();
// Whether a highlight's quote was found the last time its page was painted.
// Only pages that have actually rendered have an answer, so a missing entry
// means "not known yet", not "orphaned".
const located = new Map<string, boolean>();
let activePaper: string | null = null;
let paneOpen = false;
let token = 0;
let pending: { paperId: string; anchor: HighlightAnchor } | null = null;

const highlightsPath = (paperId: string): string => "/papers/" + encodeURIComponent(paperId) + "/highlights";
const listOf = (paperId: string | null): Highlight[] => (paperId ? (cache.get(paperId) ?? []) : []);

function setLocated(id: string, ok: boolean): void {
  located.set(id, ok);
  const body = document.getElementById("highlights-body");
  for (const row of body ? body.querySelectorAll<HTMLElement>("[data-hl]") : []) {
    if (row.dataset.hl === id) markOrphan(row, !ok);
  }
}

const ORPHAN_NOTE = "This passage is no longer in the PDF, so it cannot be shown on the page.";
function markOrphan(row: HTMLElement, orphan: boolean): void {
  row.dataset.orphan = String(orphan);
  if (orphan) row.title = ORPHAN_NOTE;
  else row.removeAttribute("title");
}

function repaint(): void {
  const pages = document.getElementById("pdf-pages");
  if (!pages) return;
  const highlights = listOf(activePaper);
  for (const pageEl of pages.querySelectorAll<HTMLElement>(".pdf-page")) paintPage(pageEl, highlights);
}

// Called by the reader once a page's text layer is in the DOM.
export function paintPageHighlights(pageEl: HTMLElement): void {
  paintPage(pageEl, listOf(activePaper));
}

function highlightRow(highlight: Highlight): HTMLElement {
  const row = el('<div class="hl-item-wrap"></div>');
  row.dataset.hl = highlight.id;
  markOrphan(row, located.get(highlight.id) === false);
  const jump = el<HTMLButtonElement>(
    '<button type="button" class="hl-row">' +
      '<span class="hl-chip" data-tag="' +
      highlight.tag +
      '">' +
      highlight.tag +
      "</span>" +
      '<span class="hl-quote">' +
      esc(highlight.quote) +
      "</span>" +
      '<span class="hl-page mono">' +
      highlight.page +
      "</span></button>",
  );
  jump.addEventListener("click", () => hooks.jumpToPage(highlight.page));
  const remove = el<HTMLButtonElement>(
    '<button type="button" class="hl-del" title="Delete this highlight" aria-label="Delete this highlight">' +
      "&times;</button>",
  );
  remove.addEventListener("click", () => void deleteHighlight(highlight));
  row.append(jump, remove);
  return row;
}

function renderList(highlights: Highlight[]): void {
  const body = $("highlights-body");
  body.innerHTML = "";
  if (!highlights.length) {
    body.appendChild(
      el('<div class="state-quiet">No highlights yet. Select a passage in the PDF and pick a tag.</div>'),
    );
    return;
  }
  for (const highlight of highlights) body.appendChild(highlightRow(highlight));
}

async function loadHighlights(paperId: string): Promise<void> {
  const cached = cache.get(paperId);
  if (cached) {
    renderList(cached);
    repaint();
    return;
  }
  const mine = ++token;
  const body = $("highlights-body");
  body.innerHTML = busyLine("reading your highlights…");
  try {
    const highlights = parseHighlights(await api<unknown>(highlightsPath(paperId)));
    if (mine !== token || activePaper !== paperId) return;
    cache.set(paperId, highlights);
    renderList(highlights);
    repaint();
  } catch (error) {
    if (mine !== token || activePaper !== paperId) return;
    body.innerHTML = '<div class="state-quiet">Could not load your highlights. ' + esc(errorMessage(error)) + "</div>";
  }
}

// Highlights are cheap to remake, so the row goes at once and the toast just
// reports — no undo window to keep the list and the corpus out of step.
async function deleteHighlight(highlight: Highlight): Promise<void> {
  const paperId = activePaper;
  if (!paperId) return;
  const remaining = listOf(paperId).filter((item) => item.id !== highlight.id);
  cache.set(paperId, remaining);
  located.delete(highlight.id);
  renderList(remaining);
  repaint();
  try {
    await api(highlightsPath(paperId) + "/" + encodeURIComponent(highlight.id), { method: "DELETE" });
    toast("Highlight deleted.");
  } catch (error) {
    toast("Could not delete the highlight: " + errorMessage(error));
    cache.delete(paperId);
    if (activePaper === paperId) void loadHighlights(paperId);
  }
}

export function setHighlightsOpen(open: boolean): void {
  paneOpen = open;
  $("highlights").hidden = !open;
  $("highlights-toggle").setAttribute("aria-expanded", String(open));
  hooks.refit();
}

// The focused paper changed. The list is fetched either way — the marks on the
// page need it even when the pane is shut.
export function focusHighlights(paperId: string | null): void {
  activePaper = paperId;
  token += 1;
  located.clear();
  hideBar();
  $("highlights-toggle").hidden = paperId === null;
  if (paperId === null) {
    if (paneOpen) setHighlightsOpen(false);
    renderList([]);
    return;
  }
  void loadHighlights(paperId);
}

// A paper whose PDF or parse was replaced: the highlights are still the
// reader's, but which of them still resolve is now an open question.
export function forgetHighlights(paperId: string): void {
  cache.delete(paperId);
  for (const highlight of listOf(paperId)) located.delete(highlight.id);
  if (activePaper === paperId) void loadHighlights(paperId);
}

// =====================================================================
// The selection toolbar
// =====================================================================
function hideBar(): void {
  pending = null;
  const bar = document.getElementById("hl-bar");
  if (bar) bar.hidden = true;
}

function placeBar(bar: HTMLElement, range: Range): void {
  if (typeof range.getBoundingClientRect !== "function") return;
  const rect = range.getBoundingClientRect();
  const width = bar.offsetWidth || 240;
  const centred = rect.left + rect.width / 2 - width / 2;
  const limit = Math.max(8, window.innerWidth - width - 8);
  bar.style.left = Math.round(Math.min(Math.max(8, centred), limit)) + "px";
  // Above the selection where there is room for it, below it otherwise.
  bar.style.top = Math.round(rect.top > 56 ? rect.top - 44 : rect.bottom + 12) + "px";
}

function textLayerOf(node: Node): Element | null {
  const element = node instanceof Element ? node : node.parentElement;
  return element ? element.closest(".textLayer") : null;
}

// Reads the live selection and offers to tag it. Anything that is not a
// selection inside the focused paper's text layer simply retires the toolbar.
export function captureSelection(): void {
  const selection = window.getSelection();
  const range = selection && !selection.isCollapsed && selection.rangeCount ? selection.getRangeAt(0) : null;
  const pageEl = range ? (textLayerOf(range.startContainer)?.closest<HTMLElement>(".pdf-page") ?? null) : null;
  const anchor = activePaper && range && pageEl ? anchorFromRange(pageEl, range) : null;
  if (!range || !anchor || !activePaper) {
    hideBar();
    return;
  }
  pending = { paperId: activePaper, anchor };
  const bar = $("hl-bar");
  bar.hidden = false;
  placeBar(bar, range);
}

// Turns the captured selection into a highlight. Nothing optimistic here: the
// id the server assigns is what the row's delete affordance and the painted mark
// are both keyed by, so the row waits for it.
export async function tagSelection(tag: HighlightTag): Promise<void> {
  const captured = pending;
  hideBar();
  if (!captured) return;
  window.getSelection()?.removeAllRanges();
  try {
    const created = parseHighlight(
      await api<unknown>(highlightsPath(captured.paperId), { method: "POST", body: { ...captured.anchor, tag } }),
    );
    if (!created) throw new Error("The server returned an invalid highlight.");
    // Reading order, matching what the list endpoint would return.
    const highlights = [...listOf(captured.paperId), created].sort((a, b) => a.page - b.page);
    cache.set(captured.paperId, highlights);
    if (activePaper !== captured.paperId) return;
    renderList(highlights);
    repaint();
    toast("Highlighted as " + tag + ".");
  } catch (error) {
    toast("Could not save the highlight: " + errorMessage(error));
  }
}

function buildBar(): void {
  const bar = $("hl-bar");
  bar.innerHTML = "";
  for (const tag of HIGHLIGHT_TAGS) {
    const button = el<HTMLButtonElement>(
      '<button type="button" class="hl-tag" data-tag="' + tag + '">' + tag + "</button>",
    );
    // The selection is what the toolbar acts on, so pressing a button must not
    // be allowed to clear it on the way to the click.
    button.addEventListener("mousedown", (event) => event.preventDefault());
    button.addEventListener("click", () => void tagSelection(tag));
    bar.appendChild(button);
  }
}

export function initHighlights(next: HighlightHooks): void {
  hooks = next;
  buildBar();
  $("highlights-toggle").addEventListener("click", () => setHighlightsOpen(!paneOpen));
  $("highlights-close").addEventListener("click", () => {
    setHighlightsOpen(false);
    $("highlights-toggle").focus();
  });
  document.addEventListener("mouseup", (event) => {
    // A press on the toolbar is not a new selection.
    if (event.target instanceof Node && document.getElementById("hl-bar")?.contains(event.target)) return;
    captureSelection();
  });
  document.addEventListener("keyup", (event) => {
    if (event.key === "Escape") hideBar();
    else if (event.shiftKey) captureSelection(); // shift-arrow selection
  });
  // A toolbar pinned to viewport coordinates cannot follow the page under it.
  $("pdf-scroll").addEventListener("scroll", hideBar);
}
