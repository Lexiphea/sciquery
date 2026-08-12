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

// Notes (F14) — the reader's own writing, kept beside the paper rather than in
// it. A note either annotates one highlight or stands alone on the paper. They
// live in the same pane because they are the same act: reading with a pencil.
export interface Note {
  id: string;
  highlight_id: string | null;
  text: string;
}

export function parseNote(value: unknown): Note | null {
  const item = record(value);
  if (!item || typeof item.id !== "string" || typeof item.text !== "string") return null;
  return { id: item.id, highlight_id: optional(item.highlight_id), text: item.text };
}
export function parseNotes(value: unknown): Note[] {
  return Array.isArray(value) ? value.map(parseNote).filter((n): n is Note => n !== null) : [];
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
// or after it, or null when the boundary is not a place in this page's text at
// all. A drag selection lands in text nodes; an element boundary is resolved
// through the child it points at.
//
// Nothing here falls back to a nearby position. A boundary outside the text
// layer — the canvas, the marks painted over it, a link hitbox, the next page —
// is unplaceable, and an unplaceable boundary declines the capture (see
// ``anchorFromRange``).
function pointAt(index: TextIndex, layer: Element, container: Node, offset: number): number | null {
  if (!layer.contains(container)) return null;
  let ord: number;
  let off = 0;
  if (container.nodeType === Node.TEXT_NODE) {
    ord = index.nodes.indexOf(container as Text);
    if (ord < 0) return null;
    off = offset;
  } else {
    const child = container.childNodes[offset] ?? null;
    ord = child ? nodeAtOrAfter(index, child, false) : nodeAtOrAfter(index, container, true);
  }
  for (let i = 0; i < index.ord.length; i++) {
    if (index.ord[i] > ord || (index.ord[i] === ord && index.off[i] >= off)) return i;
  }
  // Past the last character but still inside the layer: the end of the page's
  // text is a real position, which is what a drag off the last line means.
  return index.text.length;
}

// A highlight is a passage, not a page. Anything longer than this was not
// dragged over on purpose — it is a triple-click, a select-all, or a boundary
// that resolved somewhere the reader never put it.
const MAX_QUOTE_CHARS = 600;

// The anchor for a live selection inside one page's text layer.
export function anchorFromRange(pageEl: HTMLElement, range: Range): HighlightAnchor | null {
  const layer = pageEl.querySelector(".textLayer");
  const page = Number(pageEl.dataset.page);
  if (!layer || !Number.isInteger(page) || page < 1) return null;
  const index = buildTextIndex(layer);
  // A mark belongs to one page, and both its ends have to be places in that
  // page's text. Either one unplaceable — the next page, an element the index
  // never saw — declines the whole capture.
  const from = pointAt(index, layer, range.startContainer, range.startOffset);
  const to = pointAt(index, layer, range.endContainer, range.endOffset);
  if (from === null || to === null) return null;
  let start = from;
  let end = to;
  while (start < end && index.text[start] === " ") start += 1;
  while (end > start && index.text[end - 1] === " ") end -= 1;
  const quote = index.text.slice(start, end);
  if (!quote || quote.length > MAX_QUOTE_CHARS) return null;
  // And a selection that covers the layer's whole text is a triple-click or a
  // select-all rather than a passage, even on a page short enough to fit the cap.
  if (quote.length >= normalizeQuote(index.text).length) return null;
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

export function flashQuote(pageEl: HTMLElement, quote: string): boolean {
  pageEl.querySelector(".citationLayer")?.remove();
  const layer = pageEl.querySelector(".textLayer");
  if (!layer) return false;
  const index = buildTextIndex(layer);
  const at = locateQuote(index.text, quote);
  if (at < 0) return false;
  const marks = document.createElement("div");
  marks.className = "highlightLayer citationLayer";
  const mark = markFor(
    index,
    layer,
    { id: "citation", page: Number(pageEl.dataset.page), quote, prefix: null, suffix: null, tag: "result" },
    at,
  );
  marks.appendChild(mark);
  pageEl.appendChild(marks);
  window.setTimeout(() => marks.remove(), 4000);
  return true;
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
  // Which paper the pages currently in the viewer belong to. During a switch the
  // focused paper is already the new one while the old one's pages are still on
  // screen, and painting one paper's quotes onto another's pages would mark them
  // all orphaned.
  viewerPaper(): string | null;
}
let hooks: HighlightHooks = { jumpToPage: () => {}, refit: () => {}, viewerPaper: () => null };
const cache = new Map<string, Highlight[]>();
const noteCache = new Map<string, Note[]>();
// Whether a highlight's quote was found the last time its page was painted.
// Only pages that have actually rendered have an answer, so a missing entry
// means "not known yet", not "orphaned".
const located = new Map<string, boolean>();
let activePaper: string | null = null;
// Which row has its tag picker open, if any. One at a time: the pane is a list,
// not a form.
let picking: string | null = null;
let paneOpen = false;
let token = 0;
let pending: { paperId: string; anchor: HighlightAnchor } | null = null;

const highlightsPath = (paperId: string): string => "/papers/" + encodeURIComponent(paperId) + "/highlights";
const notesPath = (paperId: string): string => "/papers/" + encodeURIComponent(paperId) + "/notes";
const listOf = (paperId: string | null): Highlight[] => (paperId ? (cache.get(paperId) ?? []) : []);
const notesOf = (paperId: string | null): Note[] => (paperId ? (noteCache.get(paperId) ?? []) : []);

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

// Whether the pages on screen are the focused paper's. Only they can say
// anything about where its quotes are, or whether they are still there.
function viewerShowsActive(): boolean {
  return activePaper !== null && hooks.viewerPaper() === activePaper;
}

function repaint(): void {
  const pages = document.getElementById("pdf-pages");
  if (!pages || !viewerShowsActive()) return;
  const highlights = listOf(activePaper);
  for (const pageEl of pages.querySelectorAll<HTMLElement>(".pdf-page")) paintPage(pageEl, highlights);
}

// Called by the reader once a page's text layer is in the DOM.
export function paintPageHighlights(pageEl: HTMLElement): void {
  if (!viewerShowsActive()) return;
  paintPage(pageEl, listOf(activePaper));
}

function highlightRow(highlight: Highlight, note: Note | undefined): HTMLElement {
  const row = el('<div class="hl-item-wrap"></div>');
  row.dataset.hl = highlight.id;
  markOrphan(row, located.get(highlight.id) === false);
  const main = el('<div class="hl-item-main"></div>');
  // The chip is its own button rather than part of the jump: the tag already on
  // the row is the obvious place to press to change it.
  const chip = el<HTMLButtonElement>(
    '<button type="button" class="hl-chip" data-tag="' +
      highlight.tag +
      '" title="Change this tag" aria-haspopup="true" aria-expanded="' +
      String(picking === highlight.id) +
      '">' +
      highlight.tag +
      "</button>",
  );
  chip.addEventListener("click", () => {
    picking = picking === highlight.id ? null : highlight.id;
    renderList();
  });
  const jump = el<HTMLButtonElement>(
    '<button type="button" class="hl-row">' +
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
  main.append(chip, jump, remove);
  row.append(main);
  if (picking === highlight.id) row.append(tagPicker(highlight));
  // A noted highlight shows what the reader made of it, under the quote. Without
  // a note the affordance stays out of the way until the row is reached for.
  if (note) row.append(noteLine(note, highlight.id));
  else row.append(addNoteButton(highlight.id));
  return row;
}

// The same five choices the selection toolbar offers, in the same order, opened
// under the row whose tag they would change.
function tagPicker(highlight: Highlight): HTMLElement {
  const picker = el('<div class="hl-tagpick" role="group" aria-label="Change this tag"></div>');
  for (const tag of HIGHLIGHT_TAGS) {
    const button = el<HTMLButtonElement>(
      '<button type="button" class="hl-tag" data-tag="' +
        tag +
        '"' +
        (tag === highlight.tag ? ' aria-current="true"' : "") +
        ">" +
        tag +
        "</button>",
    );
    button.addEventListener("click", () => void retagHighlight(highlight, tag));
    picker.appendChild(button);
  }
  return picker;
}

// Re-tagging is a change of mind, not a new passage: the quote stays, so the
// row and the mark just change colour. Applied at once like a delete, since
// the worst case is pressing the other tag again.
async function retagHighlight(highlight: Highlight, tag: HighlightTag): Promise<void> {
  const paperId = activePaper;
  picking = null;
  if (!paperId || tag === highlight.tag) {
    renderList();
    return;
  }
  cache.set(
    paperId,
    listOf(paperId).map((item) => (item.id === highlight.id ? { ...item, tag } : item)),
  );
  renderList();
  repaint();
  try {
    await api(highlightsPath(paperId) + "/" + encodeURIComponent(highlight.id), {
      method: "PATCH",
      body: { tag },
    });
  } catch (error) {
    toast("Could not change the tag: " + errorMessage(error));
    cache.delete(paperId);
    if (activePaper === paperId) void loadHighlights(paperId);
  }
}

// The "note" affordance on a highlight row: quiet until pressed, then the same
// editor the composer uses.
function addNoteButton(highlightId: string): HTMLElement {
  const button = el<HTMLButtonElement>('<button type="button" class="hl-note-add">Add a note</button>');
  button.addEventListener("click", () => {
    const editor = noteEditor({ note: null, highlightId, placeholder: "What you make of this passage…" });
    button.replaceWith(editor);
    editor.focus();
  });
  return button;
}

// A saved note, rendered as the reader's own voice: muted, serif, and a real
// button so pressing it opens the editor from the keyboard as well as the mouse.
function noteLine(note: Note, highlightId: string | null): HTMLElement {
  const line = el<HTMLButtonElement>('<button type="button" class="hl-note" title="Edit this note"></button>');
  line.dataset.note = note.id;
  line.textContent = note.text;
  line.addEventListener("click", () => {
    const editor = noteEditor({ note, highlightId, placeholder: "" });
    line.replaceWith(editor);
    editor.focus();
  });
  return line;
}

// One standalone note: the reader's thought about the paper rather than about a
// passage of it. Deleted the way a highlight is — at once, with a toast.
function noteRow(note: Note): HTMLElement {
  const row = el('<div class="note-item"></div>');
  row.dataset.note = note.id;
  const remove = el<HTMLButtonElement>(
    '<button type="button" class="hl-del" title="Delete this note" aria-label="Delete this note">&times;</button>',
  );
  remove.addEventListener("click", () => void deleteNote(note));
  row.append(noteLine(note, null), remove);
  return row;
}

// The composer at the top of the pane: a note about the paper as a whole, with
// no passage to hang it on.
function noteComposer(): HTMLElement {
  const wrap = el('<div class="note-new"></div>');
  wrap.appendChild(noteEditor({ note: null, highlightId: null, placeholder: "Note on this paper…" }));
  return wrap;
}

// Repaint the whole pane from the cached lists: the composer, the notes that
// stand alone, then the highlights with their notes beneath them. Cheap enough
// at sidebar sizes that every edit goes through it rather than patching a row.
function renderList(): void {
  const body = $("highlights-body");
  body.innerHTML = "";
  if (activePaper === null) return;
  const highlights = listOf(activePaper);
  const notes = notesOf(activePaper);
  body.appendChild(noteComposer());
  // One note per highlight: the last one written wins the line, which is all a
  // single inline editor per row can produce. A note whose highlight is gone —
  // the passage was deleted, the thinking was not — reads as a standalone note
  // rather than disappearing.
  const present = new Set(highlights.map((highlight) => highlight.id));
  const byHighlight = new Map(
    notes
      .filter((note) => note.highlight_id && present.has(note.highlight_id))
      .map((note) => [note.highlight_id, note]),
  );
  const standalone = notes.filter((note) => byHighlight.get(note.highlight_id) !== note);
  if (standalone.length) {
    const noteList = el('<div class="note-list"></div>');
    for (const note of standalone) noteList.appendChild(noteRow(note));
    body.appendChild(noteList);
  }
  const list = el('<div class="hl-list"></div>');
  if (!highlights.length) {
    list.appendChild(
      el('<div class="state-quiet">No highlights yet. Select a passage in the PDF and pick a tag.</div>'),
    );
  }
  for (const highlight of highlights) list.appendChild(highlightRow(highlight, byHighlight.get(highlight.id)));
  body.appendChild(list);
}

async function loadHighlights(paperId: string): Promise<void> {
  if (cache.has(paperId) && noteCache.has(paperId)) {
    renderList();
    repaint();
    return;
  }
  const mine = ++token;
  const body = $("highlights-body");
  body.innerHTML = busyLine("reading your highlights…");
  try {
    // One pass, both lists: the pane has nothing useful to show with only half.
    const [highlights, notes] = await Promise.all([
      api<unknown>(highlightsPath(paperId)).then(parseHighlights),
      api<unknown>(notesPath(paperId)).then(parseNotes),
    ]);
    if (mine !== token || activePaper !== paperId) return;
    cache.set(paperId, highlights);
    noteCache.set(paperId, notes);
    renderList();
    repaint();
  } catch (error) {
    if (mine !== token || activePaper !== paperId) return;
    body.innerHTML = '<div class="state-quiet">Could not load your highlights. ' + esc(errorMessage(error)) + "</div>";
  }
}

// =====================================================================
// Writing a note
// =====================================================================
interface NoteEditorOptions {
  note: Note | null; // null for a new note
  highlightId: string | null;
  placeholder: string;
}

// The one editor every note goes through. Saving is quiet and happens on blur or
// Cmd/Ctrl-Enter, so a note is never lost to clicking away; Escape abandons the
// edit, and clearing the text is not a delete — that stays an explicit act.
function noteEditor(options: NoteEditorOptions): HTMLTextAreaElement {
  const paperId = activePaper;
  const editor = el<HTMLTextAreaElement>('<textarea class="note-input" rows="1"></textarea>');
  editor.placeholder = options.placeholder;
  editor.setAttribute("aria-label", options.note ? "Edit this note" : options.placeholder || "Write a note");
  editor.value = options.note?.text ?? "";
  let abandoned = false;
  let saving = false;
  const autosize = (): void => {
    editor.style.height = "auto";
    editor.style.height = editor.scrollHeight + "px";
  };
  editor.addEventListener("input", autosize);
  editor.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      abandoned = true;
      editor.blur();
    } else if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
      event.preventDefault();
      editor.blur();
    }
  });
  editor.addEventListener("blur", () => {
    if (saving) return;
    saving = true;
    const text = editor.value.trim();
    if (abandoned || !paperId || !text || text === (options.note?.text ?? "")) {
      renderList();
      return;
    }
    void saveNote(paperId, options, text);
  });
  return editor;
}

async function saveNote(paperId: string, options: NoteEditorOptions, text: string): Promise<void> {
  const path = notesPath(paperId);
  try {
    const saved = parseNote(
      options.note
        ? await api<unknown>(path + "/" + encodeURIComponent(options.note.id), { method: "PATCH", body: { text } })
        : await api<unknown>(path, {
            method: "POST",
            body: options.highlightId ? { text, highlight_id: options.highlightId } : { text },
          }),
    );
    if (!saved) throw new Error("The server returned an invalid note.");
    const existing = notesOf(paperId);
    noteCache.set(
      paperId,
      options.note ? existing.map((note) => (note.id === saved.id ? saved : note)) : [...existing, saved],
    );
    if (activePaper === paperId) renderList();
  } catch (error) {
    toast("Could not save the note: " + errorMessage(error));
    if (activePaper === paperId) renderList();
  }
}

// Same bargain as a highlight: the row goes at once and the toast reports, since
// a note the reader wrote is theirs to rewrite.
async function deleteNote(note: Note): Promise<void> {
  const paperId = activePaper;
  if (!paperId) return;
  noteCache.set(
    paperId,
    notesOf(paperId).filter((item) => item.id !== note.id),
  );
  renderList();
  try {
    await api(notesPath(paperId) + "/" + encodeURIComponent(note.id), { method: "DELETE" });
    toast("Note deleted.");
  } catch (error) {
    toast("Could not delete the note: " + errorMessage(error));
    noteCache.delete(paperId);
    if (activePaper === paperId) void loadHighlights(paperId);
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
  // Its note is not deleted with it: the passage was the anchor, the note was the
  // thinking. It reappears in the standalone list (see ``renderList``).
  renderList();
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
  picking = null;
  hideBar();
  $("highlights-toggle").hidden = paperId === null;
  if (paperId === null) {
    if (paneOpen) setHighlightsOpen(false);
    renderList();
    return;
  }
  void loadHighlights(paperId);
}

// A paper whose PDF or parse was replaced: the highlights are still the
// reader's, but which of them still resolve is now an open question.
export function forgetHighlights(paperId: string): void {
  // Where each quote was found is a fact about the old text, so it goes first —
  // reading the list after dropping it would have nothing left to clear.
  for (const highlight of listOf(paperId)) located.delete(highlight.id);
  cache.delete(paperId);
  // Notes survive a re-parse untouched: they quote nothing, so there is nothing
  // in them for a new text layer to invalidate.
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

// The marks and the link hitboxes are paint over the page, not part of it. A
// selection that begins or ends in one of them is the browser reaching for the
// nearest text it can find, which is not the passage the reader dragged over.
function inPaintLayer(node: Node | null): boolean {
  const element = node instanceof Element ? node : (node?.parentElement ?? null);
  return element !== null && element.closest(".highlightLayer, .linkLayer") !== null;
}

// Where the live selection begins, when that is inside a rendered page. Nothing
// editable lives in a text layer, so this also answers "not the composer".
function selectionInTextLayer(): boolean {
  const anchor = window.getSelection()?.anchorNode ?? null;
  return anchor !== null && textLayerOf(anchor) !== null;
}

// Reads the live selection and offers to tag it. Anything that is not a
// selection inside the focused paper's text layer simply retires the toolbar.
export function captureSelection(): void {
  const selection = window.getSelection();
  const range = selection && !selection.isCollapsed && selection.rangeCount ? selection.getRangeAt(0) : null;
  const onPaint = selection !== null && (inPaintLayer(selection.anchorNode) || inPaintLayer(selection.focusNode));
  const pageEl =
    range && !onPaint ? (textLayerOf(range.startContainer)?.closest<HTMLElement>(".pdf-page") ?? null) : null;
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
    renderList();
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
    // Shift-arrow grows a selection in the page, but Shift is also just the
    // capitals key: a keystroke only reaches the toolbar when the selection it
    // could have grown is one inside a text layer. Typing in the composer or a
    // note editor is left alone — including the pending capture it would retire.
    else if (event.shiftKey && selectionInTextLayer()) captureSelection();
  });
  // A toolbar pinned to viewport coordinates cannot follow the page under it.
  $("pdf-scroll").addEventListener("scroll", hideBar);
}
