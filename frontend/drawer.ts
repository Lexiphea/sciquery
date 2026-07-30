// Right-side paper-detail drawer: metadata + abstract, References / Cited-by /
// Papers-like-this tabs, "Open in reader". Link colors follow the semantic
// system: blue for corpus papers, arXiv red for external identifiers.
import { api } from "./api.js";
import { emit } from "./bus.js";
import { $, el, esc, metaLine, scrim, skeleton, toast } from "./dom.js";
import type { Metadata } from "./types.js";

interface VersionEntry {
  version?: string | null;
  seen_at?: string | null;
  source_updated_at?: string | null;
}

interface Paper extends Metadata {
  paper_id: string;
  title: string;
  abstract?: string | null;
  arxiv_id?: string | null;
  doi?: string | null;
  source_url?: string | null;
  pdf_url?: string | null;
  license?: string | null;
  arxiv_version?: string | null;
  version_history?: VersionEntry[] | null;
  cited_by_count?: number | null;
  keywords?: string[] | null;
  field_of_study?: string | null;
}

interface Citation {
  cited_paper_id?: string | null;
  citing_paper_id?: string | null;
  cited_title?: string | null;
  citing_title?: string | null;
  normalized_title?: string | null;
  raw_reference?: string | null;
  resolution_confidence?: number | null;
  resolution_method?: string | null;
  citation_marker?: string | null;
  year?: number | string | null;
  section_name?: string | null;
  intent?: string | null;
  context_sentence?: string | null;
  context_paragraph?: string | null;
}

type SimilarRelation = "vector" | "semantic" | "cites" | "cited_by";

interface SimilarPaper extends Metadata {
  paper_id: string;
  title?: string | null;
  relation: SimilarRelation;
  score?: number | null;
}

type CitationDirection = "out" | "in";

let activePaperId: string | null = null;
let lastFocus: HTMLElement | null = null;
// The teardown closeDrawer() defers until the slide-out has played, held so a
// re-open inside that window can cancel it.
let closeTimer: ReturnType<typeof setTimeout> | null = null;
const METHOD_LABELS: Record<string, string> = { doi: "DOI match", arxiv: "arXiv match", heuristic: "title match" };

// =====================================================================
// Citation intent — a signal, not decoration.
//
// The extractor labels a citation with why it was made. Two of those labels are
// adversarial (this work is contradicted or limited by the citing paper) and
// those are the ones a reader is hunting for, so they lead the filter row and
// carry the only colour. The routine labels stay grey: painting all six would
// make none of them mean anything.
// =====================================================================

const INTENT_ORDER = ["contradiction", "limitation", "extension", "comparison", "method", "background"];
// Chip modifier classes. Absent = the routine grey treatment.
const INTENT_TONE: Record<string, string> = { contradiction: "bad", limitation: "warn" };
export const CONTRADICTION = "contradiction";

export interface IntentCount {
  intent: string;
  count: number;
}

/** Intents actually present in `items`, adversarial ones first, with counts. */
export function intentCounts(items: Citation[]): IntentCount[] {
  const tally = new Map<string, number>();
  for (const c of items) {
    const intent = (c.intent || "").trim();
    if (intent) tally.set(intent, (tally.get(intent) || 0) + 1);
  }
  return [...tally]
    .map(([intent, count]) => ({ intent, count }))
    .sort((a, b) => intentRank(a.intent) - intentRank(b.intent) || a.intent.localeCompare(b.intent));
}

function intentRank(intent: string): number {
  const at = INTENT_ORDER.indexOf(intent);
  return at < 0 ? INTENT_ORDER.length : at;
}

/**
 * Rows matching any active intent. An empty set means "no filter", so every row
 * shows — including the ones the extractor never labelled, which no chip can
 * select and which a filtered view therefore drops.
 */
export function filterByIntent(items: Citation[], active: ReadonlySet<string>): Citation[] {
  if (!active.size) return items;
  return items.filter((c) => !!c.intent && active.has(c.intent.trim()));
}

// =====================================================================
// BibTeX — generated from the record the drawer already holds.
// =====================================================================

// The characters BibTeX reads as markup. Replaced in one pass so the braces the
// backslash form introduces are not themselves escaped.
const BIBTEX_SPECIAL: Record<string, string> = {
  "\\": "\\textbackslash{}",
  "{": "\\{",
  "}": "\\}",
  $: "\\$",
  "&": "\\&",
  "%": "\\%",
  "#": "\\#",
  _: "\\_",
  "~": "\\textasciitilde{}",
  "^": "\\textasciicircum{}",
};
// Latin letters that carry no combining mark to strip, so NFD leaves them whole.
const FOLD_EXTRA: Record<string, string> = {
  ø: "o",
  đ: "d",
  ð: "d",
  ł: "l",
  ß: "ss",
  æ: "ae",
  œ: "oe",
  þ: "th",
  ı: "i",
};

function bibEscape(value: string): string {
  return value.replace(/[\\{}$&%#_~^]/g, (ch) => BIBTEX_SPECIAL[ch] || ch);
}

/** Lowercase, decompose-and-drop accents, then keep only [a-z0-9]. */
function fold(value: string): string {
  return value
    .toLowerCase()
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/./g, (ch) => FOLD_EXTRA[ch] || ch)
    .replace(/[^a-z0-9]/g, "");
}

function lastName(author: string | undefined): string {
  if (!author) return "";
  const comma = author.indexOf(",");
  if (comma > 0) return author.slice(0, comma);
  const parts = author.trim().split(/\s+/);
  return parts[parts.length - 1] || "";
}

/** firstauthorlastname + year + firsttitleword, lowercased and ASCII-folded. */
export function citeKey(paper: Paper): string {
  const who = fold(lastName(paper.authors?.[0] || undefined));
  const when = paper.year ? fold(String(paper.year)) : "";
  const what = (paper.title || "").split(/\s+/).map(fold).find(Boolean) || "";
  return who + when + what || fold(paper.paper_id) || "paper";
}

/**
 * `@article` once there is a venue or a DOI to point at, `@misc` otherwise —
 * with arXiv's recommended eprint/archivePrefix pair whenever we know the
 * arXiv id, in either shape.
 */
export function bibtex(paper: Paper): string {
  const kind = paper.venue || paper.doi ? "article" : "misc";
  const fields: Array<[string, string]> = [];
  const put = (name: string, value: string | null | undefined): void => {
    if (value) fields.push([name, bibEscape(value)]);
  };
  put("title", paper.title);
  put("author", (paper.authors || []).filter(Boolean).join(" and "));
  if (kind === "article") put("journal", paper.venue);
  put("year", paper.year ? String(paper.year) : null);
  put("doi", paper.doi);
  if (paper.arxiv_id) {
    put("eprint", paper.arxiv_id);
    put("archivePrefix", "arXiv");
  }
  put("url", paper.source_url);
  const body = fields.map(([name, value]) => "  " + name + " = {" + value + "}").join(",\n");
  return "@" + kind + "{" + citeKey(paper) + ",\n" + body + "\n}";
}

// =====================================================================

export async function openPaperDrawer(paperId: string): Promise<void> {
  const drawer = $("drawer");
  // A close still in flight has already dropped .show and popped the scrim but
  // has not hidden the node yet, so `hidden` alone would report the drawer as
  // open and skip re-opening it — then the pending teardown would wipe what we
  // just rendered. Cancel it and treat the re-open as a first open.
  const reopening = closeTimer != null;
  if (closeTimer != null) {
    clearTimeout(closeTimer);
    closeTimer = null;
  }
  const firstOpen = drawer.hidden || reopening;
  activePaperId = paperId;
  if (firstOpen) {
    lastFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    drawer.hidden = false;
    scrim.push(closeDrawer);
    // .show goes on immediately: the slide-in is a transition out of
    // @starting-style, so it does not need the class to land a frame later.
    drawer.classList.add("show");
  }
  // The record's shape is fixed — title, meta line, abstract, reference rows —
  // so a skeleton holds the layout still instead of a spinner that shifts it.
  drawer.setAttribute("aria-busy", "true");
  drawer.innerHTML =
    '<div class="drawer-head"><div class="drawer-top">' +
    skeleton(["74%", "48%"]) +
    closeBtn() +
    "</div></div>" +
    '<div class="drawer-body">' +
    skeleton(["100%", "96%", "92%", "58%"]) +
    "</div>";
  wireClose();
  let paper: Paper;
  let citations: Citation[];
  let citedBy: Citation[];
  // null distinguishes "the request failed" from "there are no neighbours":
  // the first earns a retry, the second earns silence.
  let similar: SimilarPaper[] | null;
  try {
    paper = await api<Paper>("/papers/" + encodeURIComponent(paperId));
    [citations, citedBy, similar] = await Promise.all([
      api<Citation[]>("/papers/" + encodeURIComponent(paperId) + "/citations").catch(() => []),
      api<Citation[]>("/papers/" + encodeURIComponent(paperId) + "/cited-by").catch(() => []),
      fetchSimilar(paperId),
    ]);
  } catch (e) {
    if (activePaperId !== paperId) return;
    drawer.removeAttribute("aria-busy");
    drawer.innerHTML =
      '<div class="drawer-head"><div class="drawer-top"><div></div>' +
      closeBtn() +
      "</div></div>" +
      '<div class="drawer-body"><div class="error-state"><strong>Could not load this paper.</strong>' +
      esc(e instanceof Error ? e.message : String(e)) +
      "</div></div>";
    wireClose();
    return;
  }
  if (activePaperId !== paperId) return;
  render(paper, citations || [], citedBy || [], similar);
}

function fetchSimilar(paperId: string): Promise<SimilarPaper[] | null> {
  return api<SimilarPaper[]>("/papers/" + encodeURIComponent(paperId) + "/similar?limit=8")
    .then((rows) => rows || [])
    .catch(() => null);
}

export function closeDrawer(): void {
  if (activePaperId == null) return;
  activePaperId = null;
  const drawer = $("drawer");
  drawer.classList.remove("show");
  scrim.pop();
  closeTimer = setTimeout(() => {
    closeTimer = null;
    drawer.hidden = true;
    drawer.innerHTML = "";
  }, 200);
  if (lastFocus) lastFocus.focus();
}
export function drawerIsOpen(): boolean {
  return activePaperId != null;
}
function closeBtn(): string {
  return '<button type="button" class="tool-btn drawer-close-btn" aria-label="Close">Close</button>';
}
function wireClose(): void {
  const btn = $("drawer").querySelector<HTMLButtonElement>(".drawer-close-btn");
  if (btn) {
    btn.addEventListener("click", closeDrawer);
    btn.focus();
  }
}

function render(paper: Paper, citations: Citation[], citedBy: Citation[], similar: SimilarPaper[] | null): void {
  const drawer = $("drawer");
  drawer.removeAttribute("aria-busy");
  const head = el('<div class="drawer-head"></div>');
  head.appendChild(
    el(
      '<div class="drawer-top"><h2 class="drawer-title">' +
        esc(paper.title || paper.paper_id) +
        "</h2>" +
        closeBtn() +
        "</div>",
    ),
  );
  const sub = metaLine(paper);
  const stat =
    typeof paper.cited_by_count === "number"
      ? '<span class="drawer-stat"' +
        (sub ? ' data-sep="1"' : "") +
        ">cited " +
        esc(paper.cited_by_count.toLocaleString("en-US")) +
        " times</span>"
      : "";
  if (sub || stat) head.appendChild(el('<div class="drawer-sub">' + esc(sub) + stat + "</div>"));

  const contested = countIntent(citedBy, CONTRADICTION);
  const ids = el('<div class="drawer-ids"></div>');
  if (paper.arxiv_id) {
    ids.appendChild(
      el(
        '<a class="ext" href="https://arxiv.org/abs/' +
          esc(encodeURIComponent(paper.arxiv_id)) +
          '" target="_blank" rel="noopener">arXiv:' +
          esc(paper.arxiv_id) +
          "</a>",
      ),
    );
  }
  if (paper.doi) {
    ids.appendChild(
      el(
        '<a class="ext" href="https://doi.org/' +
          esc(encodeURIComponent(paper.doi)) +
          '" target="_blank" rel="noopener">doi:' +
          esc(paper.doi) +
          "</a>",
      ),
    );
  }
  const oa = openAccessUrl(paper);
  if (oa) {
    ids.appendChild(el('<a class="ext" href="' + esc(oa) + '" target="_blank" rel="noopener">open access PDF</a>'));
  }
  const bibBtn = el<HTMLButtonElement>('<button type="button" class="id-action">BibTeX</button>');
  ids.appendChild(bibBtn);
  ids.appendChild(el('<span class="plain-id">' + esc(paper.paper_id) + "</span>"));
  head.appendChild(ids);

  const record = recordLine(paper);
  if (record) head.appendChild(el('<div class="drawer-record">' + esc(record) + "</div>"));
  if (paper.keywords?.length) head.appendChild(keywordChips(paper.keywords));

  const actions = el('<div class="drawer-actions"></div>');
  const readBtn = el('<button type="button" class="btn primary">Open in reader</button>');
  readBtn.addEventListener("click", () => {
    closeDrawer();
    emit("open-reader", paper.paper_id);
  });
  const graphBtn = el('<button type="button" class="btn ghost">Explore in graph</button>');
  graphBtn.addEventListener("click", () => {
    closeDrawer();
    emit("seed-graph", { paperId: paper.paper_id, title: paper.title });
  });
  actions.appendChild(readBtn);
  actions.appendChild(graphBtn);
  head.appendChild(actions);
  if (paper.abstract) head.appendChild(el('<div class="drawer-abstract">' + esc(paper.abstract) + "</div>"));

  const tabs = el('<div class="drawer-tabs" role="tablist"></div>');
  const body = el('<div class="drawer-body"></div>');
  const addTab = (name: string, label: string, count: number | null): HTMLElement => {
    tabs.appendChild(
      el(
        '<button type="button" class="drawer-tab" role="tab" data-tab="' +
          name +
          '" aria-selected="' +
          String(!tabs.children.length) +
          '" aria-controls="drawer-pane-' +
          name +
          '">' +
          esc(label) +
          (count == null ? "" : ' <span class="count">' + count + "</span>") +
          "</button>",
      ),
    );
    const pane = el(
      '<div id="drawer-pane-' +
        name +
        '" role="tabpanel" data-pane="' +
        name +
        '"' +
        (body.children.length ? " hidden" : "") +
        "></div>",
    );
    body.appendChild(pane);
    return pane;
  };

  const refsPane = addTab("refs", "References", citations.length);
  const citedPane = addTab("citedby", "Cited by", citedBy.length);
  const refsFilter = new Set<string>();
  const citedFilter = new Set<string>();
  renderCitationPane(refsPane, citations, "out", refsFilter);
  renderCitationPane(citedPane, citedBy, "in", citedFilter);
  // A neighbour list that loaded and came back empty is not worth a tab; one
  // that failed keeps its tab so the retry has somewhere to live.
  if (similar == null || similar.length) {
    const simPane = addTab("similar", "Papers like this", similar ? similar.length : null);
    renderSimilarPane(simPane, similar, paper.paper_id);
  }

  drawer.innerHTML = "";
  drawer.appendChild(head);
  drawer.appendChild(tabs);
  drawer.appendChild(body);

  const selectTab = (name: string): void => {
    tabs.querySelectorAll<HTMLElement>(".drawer-tab").forEach((t) => {
      t.setAttribute("aria-selected", String(t.dataset.tab === name));
    });
    body.querySelectorAll<HTMLElement>("[data-pane]").forEach((p) => {
      p.hidden = p.dataset.pane !== name;
    });
  };
  tabs.querySelectorAll<HTMLElement>(".drawer-tab").forEach((tab) => {
    tab.addEventListener("click", () => selectTab(tab.dataset.tab || "refs"));
  });

  if (contested) {
    // Understated, and the word carries the meaning — the colour only seconds it.
    const mark = el<HTMLButtonElement>(
      '<button type="button" class="contested-mark">contested — ' +
        contested +
        " contradicting citation" +
        (contested === 1 ? "" : "s") +
        "</button>",
    );
    mark.addEventListener("click", () => {
      citedFilter.clear();
      citedFilter.add(CONTRADICTION);
      renderCitationPane(citedPane, citedBy, "in", citedFilter);
      selectTab("citedby");
      citedPane.querySelector<HTMLElement>(".intent-chip")?.focus();
    });
    head.insertBefore(mark, ids);
  }

  bibBtn.addEventListener("click", () => {
    void copyBibtex(paper, head, ids);
  });
  wireClose();
}

function countIntent(items: Citation[], intent: string): number {
  return items.filter((c) => (c.intent || "").trim() === intent).length;
}

/**
 * The provider's open-access PDF, unless it is just our own stored copy.
 * Only http(s) is a link: `local_pdf` ingestion parks absolute filesystem
 * paths in this field, and any other scheme a provider hands us — `javascript:`
 * above all — has no business reaching an href.
 */
export function openAccessUrl(paper: Pick<Paper, "paper_id" | "pdf_url">): string | null {
  const url = paper.pdf_url;
  if (!url || !/^https?:\/\//i.test(url)) return null;
  const ours = "/papers/" + encodeURIComponent(paper.paper_id) + "/pdf";
  return url === ours || url.endsWith(ours) ? null : url;
}

/** "v3 · updated 2024-03-12 · CC BY 4.0" — omitted entirely when we know none of it. */
function recordLine(paper: Paper): string {
  const history = paper.version_history || [];
  const newest = history[history.length - 1];
  const parts: string[] = [];
  const version = paper.arxiv_version || newest?.version;
  if (version) parts.push(/^v/.test(version) ? version : "v" + version);
  const updated = isoDate(newest?.source_updated_at) || isoDate(newest?.seen_at);
  if (updated) parts.push("updated " + updated);
  if (paper.license) parts.push(paper.license);
  return parts.join(" · ");
}

function isoDate(value: string | null | undefined): string | null {
  const match = /^\d{4}-\d{2}-\d{2}/.exec(value || "");
  return match ? match[0] : null;
}

// Non-interactive chips: subject labels, not filters. Long keyword lists are
// noise past the first handful, so the tail is behind one click.
const KEYWORD_CAP = 8;
function keywordChips(keywords: string[]): HTMLElement {
  const wrap = el('<div class="drawer-kw"></div>');
  const fill = (all: boolean): void => {
    wrap.innerHTML = "";
    const shown = all ? keywords : keywords.slice(0, KEYWORD_CAP);
    for (const kw of shown) wrap.appendChild(el('<span class="kw">' + esc(kw) + "</span>"));
    if (all || keywords.length <= KEYWORD_CAP) return;
    const more = el<HTMLButtonElement>(
      '<button type="button" class="kw kw-more">+' + (keywords.length - KEYWORD_CAP) + " more</button>",
    );
    more.addEventListener("click", () => fill(true));
    wrap.appendChild(more);
  };
  fill(false);
  return wrap;
}

async function copyBibtex(paper: Paper, head: HTMLElement, after: HTMLElement): Promise<void> {
  const text = bibtex(paper);
  try {
    if (!navigator.clipboard?.writeText) throw new Error("clipboard unavailable");
    await navigator.clipboard.writeText(text);
    toast("copied BibTeX");
    return;
  } catch {
    // No clipboard (or it refused): put the entry on screen, selected, so the
    // browser's own copy still works.
    head.querySelector(".bibtex-out")?.remove();
    const pre = el<HTMLPreElement>('<pre class="bibtex-out" tabindex="0"></pre>');
    pre.textContent = text;
    head.insertBefore(pre, after.nextSibling);
    const range = document.createRange();
    range.selectNodeContents(pre);
    const selection = window.getSelection();
    selection?.removeAllRanges();
    selection?.addRange(range);
    pre.focus();
  }
}

// ---------- citation panes ----------

function renderCitationPane(pane: HTMLElement, items: Citation[], dir: CitationDirection, active: Set<string>): void {
  pane.innerHTML = "";
  if (!items.length) {
    pane.appendChild(
      el(
        dir === "out"
          ? '<div class="empty-tab"><span class="big">No references resolved yet.</span>' +
              "<p>No parsed references link this paper into the corpus. Grow the corpus from the Ask view to pull in the works it cites.</p></div>"
          : '<div class="empty-tab"><span class="big">Not cited in the corpus yet.</span>' +
              "<p>No corpus paper cites this one. Incoming citations appear here as the corpus grows.</p></div>",
      ),
    );
    return;
  }
  const counts = intentCounts(items);
  if (counts.length) {
    const row = el('<div class="intent-filter" role="group" aria-label="Filter by citation intent"></div>');
    counts.forEach(({ intent, count }, at) => {
      const tone = INTENT_TONE[intent];
      const chip = el<HTMLButtonElement>(
        '<button type="button" class="intent-chip' +
          (tone ? " " + tone : "") +
          '" aria-pressed="' +
          String(active.has(intent)) +
          '">' +
          esc(intent) +
          ' <span class="i-count">' +
          count +
          "</span></button>",
      );
      chip.addEventListener("click", () => {
        if (active.has(intent)) active.delete(intent);
        else active.add(intent);
        // The pane is rebuilt from scratch, so the chip that was just pressed is
        // a new element; the chip order is stable, so its index finds it again.
        renderCitationPane(pane, items, dir, active);
        pane.querySelectorAll<HTMLElement>(".intent-chip")[at]?.focus();
      });
      row.appendChild(chip);
    });
    pane.appendChild(row);
  }
  const list = el('<div class="ref-list"></div>');
  for (const c of filterByIntent(items, active)) list.appendChild(refRow(c, dir));
  pane.appendChild(list);
}

function refRow(c: Citation, dir: CitationDirection): HTMLElement {
  const resolvedId = dir === "out" ? c.cited_paper_id : c.citing_paper_id;
  const resolvedTitle = dir === "out" ? c.cited_title : c.citing_title;
  const title =
    resolvedTitle || c.normalized_title || c.raw_reference || (dir === "out" ? "Unresolved reference" : resolvedId);
  const node = el('<div class="ref' + (resolvedId ? " resolved" : "") + '"></div>');
  if (resolvedId) {
    const t = el('<button type="button" class="ref-title xref linky">' + esc(title) + "</button>");
    t.addEventListener("click", () => openPaperDrawer(resolvedId));
    node.appendChild(t);
  } else {
    node.appendChild(el('<div class="ref-title">' + esc(title) + "</div>"));
  }
  const tags = el('<div class="ref-tags"></div>');
  const intent = (c.intent || "").trim();
  if (intent) {
    const tone = INTENT_TONE[intent];
    tags.appendChild(el('<span class="tag intent' + (tone ? " " + tone : "") + '">' + esc(intent) + "</span>"));
  }
  if (resolvedId) {
    const conf =
      typeof c.resolution_confidence === "number" ? " · " + Math.round(c.resolution_confidence * 100) + "%" : "";
    const method = c.resolution_method;
    tags.appendChild(
      el(
        '<span class="tag resolved">' +
          esc((method && METHOD_LABELS[method]) || method || "in corpus") +
          conf +
          "</span>",
      ),
    );
  } else if (dir === "out") {
    tags.appendChild(el('<span class="tag">unresolved</span>'));
  }
  if (c.citation_marker) tags.appendChild(el('<span class="tag">[' + esc(c.citation_marker) + "]</span>"));
  if (c.year) tags.appendChild(el('<span class="tag">' + esc(c.year) + "</span>"));
  if (c.section_name) tags.appendChild(el('<span class="tag">' + esc(c.section_name) + "</span>"));
  if (tags.children.length) node.appendChild(tags);
  const ctx = c.context_sentence || c.context_paragraph;
  if (ctx) node.appendChild(el('<div class="ref-ctx">' + esc(ctx) + "</div>"));
  return node;
}

// ---------- papers like this ----------

// Phrased from the neighbour's side, because the neighbour is what the row is:
// the backend's `cites` means *this* paper cites the neighbour.
const RELATION_LABELS: Record<SimilarRelation, string> = {
  cites: "cited by this",
  cited_by: "cites this",
  semantic: "semantically similar",
  vector: "nearby in vector space",
};

function renderSimilarPane(pane: HTMLElement, rows: SimilarPaper[] | null, paperId: string): void {
  pane.innerHTML = "";
  if (rows == null) {
    const retry = el<HTMLButtonElement>('<button type="button" class="xref linky">retry</button>');
    const line = el('<div class="quiet-fail">couldn\'t load — </div>');
    line.appendChild(retry);
    retry.addEventListener("click", () => {
      pane.innerHTML = skeleton(["82%", "70%", "76%"]);
      void fetchSimilar(paperId).then((again) => {
        if (activePaperId !== paperId) return;
        renderSimilarPane(pane, again, paperId);
      });
    });
    pane.appendChild(line);
    return;
  }
  if (!rows.length) {
    pane.appendChild(el('<div class="quiet-fail">nothing similar in the corpus yet.</div>'));
    return;
  }
  const list = el('<div class="sim-list"></div>');
  for (const row of rows) {
    const node = el<HTMLButtonElement>('<button type="button" class="sim-row"></button>');
    node.appendChild(el('<span class="sim-title">' + esc(row.title || row.paper_id) + "</span>"));
    const meta = metaLine(row);
    if (meta) node.appendChild(el('<span class="sim-meta">' + esc(meta) + "</span>"));
    node.appendChild(el('<span class="sim-why">' + esc(RELATION_LABELS[row.relation] || row.relation) + "</span>"));
    node.addEventListener("click", () => openPaperDrawer(row.paper_id));
    list.appendChild(node);
  }
  pane.appendChild(list);
}
