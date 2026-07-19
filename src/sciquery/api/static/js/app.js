// SciQuery shell: view switching, cross-view navigation, escape handling.

import { api } from "./api.js";
import { $, scrim } from "./dom.js";
import { on } from "./bus.js";
import * as read from "./read.js";
import * as ask from "./ask.js";
import * as graph from "./graph.js";

const VIEWS = {
  read: { el: "view-read", activate: read.activate },
  ask: { el: "view-ask", activate: ask.activate },
  graph: { el: "view-graph", activate: graph.activate },
};

let current = null;

function showView(name) {
  if (!VIEWS[name] || current === name) return;
  current = name;
  try { history.replaceState(null, "", "#" + name); } catch { /* sandboxed */ }
  for (const [key, v] of Object.entries(VIEWS)) {
    $(v.el).hidden = key !== name;
  }
  document.querySelectorAll(".nav-link").forEach((b) => {
    if (b.dataset.view === name) b.setAttribute("aria-current", "page");
    else b.removeAttribute("aria-current");
  });
  VIEWS[name].activate();
}

function wireNav() {
  document.querySelectorAll(".nav-link").forEach((b) => {
    b.addEventListener("click", () => showView(b.dataset.view));
  });
}

function wireEscape() {
  $("scrim").addEventListener("click", () => scrim.closeTop());
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    if (scrim.closeTop()) return;         // drawer or a narrow-width overlay
    if (graph.suggestOpen()) return;      // typeahead dropdown
    graph.panelOpen();                    // graph detail panel
  });
}

async function boot() {
  read.init();
  ask.init();
  graph.init();
  wireNav();
  wireEscape();

  on("open-reader", () => showView("read"));
  on("seed-graph", () => showView("graph"));
  on("show-ask-grow", () => {
    showView("ask");
    $("grow-fold").open = true;
    $("grow-fold").scrollIntoView({ block: "center" });
  });

  // Default view: the #hash if given, else Read — unless the corpus is
  // empty, in which case Ask carries the "grow the corpus" affordances.
  const fromHash = (location.hash || "").slice(1);
  let start = VIEWS[fromHash] ? fromHash : "read";
  if (!VIEWS[fromHash]) {
    try {
      const papers = await api("/papers?limit=1");
      if (!papers || !papers.length) start = "ask";
    } catch { /* API down: Read shows its own error state */ }
  }
  showView(start);
}

boot();
