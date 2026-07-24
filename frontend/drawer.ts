// Right-side paper-detail drawer: metadata + abstract, References / Cited-by
// tabs, "Open in reader". Link colors follow the semantic system: blue for
// corpus papers, arXiv red for external identifiers.
import { api } from "./api.js";
import { emit } from "./bus.js";
import { $, el, esc, metaLine, scrim, skeleton } from "./dom.js";
import type { Metadata } from "./types.js";

interface Paper extends Metadata {
  paper_id: string;
  title: string;
  abstract?: string | null;
  arxiv_id?: string | null;
  doi?: string | null;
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

type CitationDirection = "out" | "in";

let activePaperId: string | null = null;
let lastFocus: HTMLElement | null = null;
const METHOD_LABELS: Record<string, string> = { doi: "DOI match", arxiv: "arXiv match", heuristic: "title match" };
export async function openPaperDrawer(paperId: string): Promise<void> {
  const drawer = $("drawer");
  const firstOpen = drawer.hidden;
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
  try {
    paper = await api<Paper>("/papers/" + encodeURIComponent(paperId));
    [citations, citedBy] = await Promise.all([
      api<Citation[]>("/papers/" + encodeURIComponent(paperId) + "/citations").catch(() => []),
      api<Citation[]>("/papers/" + encodeURIComponent(paperId) + "/cited-by").catch(() => []),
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
  render(paper, citations || [], citedBy || []);
}
export function closeDrawer(): void {
  if (activePaperId == null) return;
  activePaperId = null;
  const drawer = $("drawer");
  drawer.classList.remove("show");
  scrim.pop();
  setTimeout(() => {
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
function render(paper: Paper, citations: Citation[], citedBy: Citation[]): void {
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
  if (sub) head.appendChild(el('<div class="drawer-sub">' + esc(sub) + "</div>"));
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
  ids.appendChild(el('<span class="plain-id">' + esc(paper.paper_id) + "</span>"));
  head.appendChild(ids);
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
  tabs.appendChild(
    el(
      '<button type="button" class="drawer-tab" role="tab" data-tab="refs" aria-selected="true">References <span class="count">' +
        citations.length +
        "</span></button>",
    ),
  );
  tabs.appendChild(
    el(
      '<button type="button" class="drawer-tab" role="tab" data-tab="citedby" aria-selected="false">Cited by <span class="count">' +
        citedBy.length +
        "</span></button>",
    ),
  );
  const body = el('<div class="drawer-body"></div>');
  const refsPane = el('<div data-pane="refs"></div>');
  const citedPane = el('<div data-pane="citedby" hidden></div>');
  renderRefs(refsPane, citations, "out");
  renderRefs(citedPane, citedBy, "in");
  body.appendChild(refsPane);
  body.appendChild(citedPane);
  drawer.innerHTML = "";
  drawer.appendChild(head);
  drawer.appendChild(tabs);
  drawer.appendChild(body);
  tabs.querySelectorAll<HTMLElement>(".drawer-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      tabs.querySelectorAll<HTMLElement>(".drawer-tab").forEach((t) => {
        t.setAttribute("aria-selected", String(t === tab));
      });
      body.querySelectorAll<HTMLElement>("[data-pane]").forEach((p) => {
        p.hidden = p.dataset.pane !== tab.dataset.tab;
      });
    });
  });
  wireClose();
}
function renderRefs(pane: HTMLElement, items: Citation[], dir: CitationDirection): void {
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
  const list = el('<div class="ref-list"></div>');
  items.forEach((c) => {
    list.appendChild(refRow(c, dir));
  });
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
  if (c.intent) tags.appendChild(el('<span class="tag">' + esc(c.intent) + "</span>"));
  if (tags.children.length) node.appendChild(tags);
  const ctx = c.context_sentence || c.context_paragraph;
  if (ctx) node.appendChild(el('<div class="ref-ctx">' + esc(ctx) + "</div>"));
  return node;
}
