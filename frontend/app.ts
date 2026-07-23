// SciQuery shell: view switching, cross-view navigation, escape handling.
import { api } from "./api.js";
import { $, scrim } from "./dom.js";
import { on } from "./bus.js";
import * as read from "./read.js";
import * as ask from "./ask.js";
import * as graph from "./graph.js";
import type { PaperSummary } from "./types.js";

type ViewName = "read" | "ask" | "graph";
const VIEWS: Record<ViewName, { el: string; activate: () => void | Promise<void> }> = {
  read: { el: "view-read", activate: read.activate },
  ask: { el: "view-ask", activate: ask.activate },
  graph: { el: "view-graph", activate: graph.activate },
};
let current: ViewName | null = null;
function isViewName(value: string | undefined): value is ViewName { return !!value && value in VIEWS; }

function showView(name: ViewName): void {
  if (current === name) return;
  current = name;
  try { history.replaceState(null, "", "#" + name); } catch { /* sandboxed */ }
  for (const [key, view] of Object.entries(VIEWS) as Array<[ViewName, (typeof VIEWS)[ViewName]]>) $(view.el).hidden = key !== name;
  document.querySelectorAll<HTMLElement>(".nav-link").forEach((button) => {
    if (button.dataset.view === name) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  });
  void VIEWS[name].activate();
}

function wireNav(): void {
  document.querySelectorAll<HTMLElement>(".nav-link").forEach((button) => {
    button.addEventListener("click", () => { if (isViewName(button.dataset.view)) showView(button.dataset.view); });
  });
}
function wireEscape(): void {
  $("scrim").addEventListener("click", () => scrim.closeTop());
  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    if (scrim.closeTop() || graph.suggestOpen()) return;
    graph.panelOpen();
  });
}

async function boot(): Promise<void> {
  read.init(); ask.init(); graph.init(); wireNav(); wireEscape();
  on("open-reader", (paperId) => { showView("read"); read.openPaper(paperId); });
  on("seed-graph", ({ paperId, title }) => { showView("graph"); graph.seedFrom(paperId, title); });
  on("show-ask-grow", () => {
    showView("ask");
    const fold = $<HTMLDetailsElement>("grow-fold");
    fold.open = true; fold.scrollIntoView({ block: "center" });
  });
  const fromHash = (location.hash || "").slice(1);
  let start: ViewName = isViewName(fromHash) ? fromHash : "read";
  if (!isViewName(fromHash)) {
    try { if (!(await api<PaperSummary[]>("/papers?limit=1")).length) start = "ask"; }
    catch { /* API down: Read shows its own error state */ }
  }
  showView(start);
}
void boot();
