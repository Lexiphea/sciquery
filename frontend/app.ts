// SciQuery shell: view switching, cross-view navigation, escape handling.

import { on } from "./bus.js";
import * as digest from "./digest.js";
import { $, scrim } from "./dom.js";
import * as read from "./read.js";

type AskModule = typeof import("./ask.js");
let askModule: Promise<AskModule> | null = null;
function loadAskModule(): Promise<AskModule> {
  askModule ??= import("./ask.js").then((module) => {
    module.init();
    return module;
  });
  return askModule;
}

type GraphModule = typeof import("./graph.js");
let graphModule: Promise<GraphModule> | null = null;
function loadGraphModule(): Promise<GraphModule> {
  graphModule ??= import("./graph.js").then((module) => {
    module.init();
    return module;
  });
  return graphModule;
}

type ViewName = "read" | "ask" | "graph";
type View = { el: string; activate: (isCurrent: () => boolean) => void | Promise<void> };
const VIEWS: Record<ViewName, View> = {
  read: {
    el: "view-read",
    activate: (isCurrent) => {
      if (isCurrent()) return read.activate();
    },
  },
  ask: {
    el: "view-ask",
    activate: async (isCurrent) => {
      const ask = await loadAskModule();
      if (isCurrent()) ask.activate();
    },
  },
  graph: {
    el: "view-graph",
    activate: async (isCurrent) => {
      const graph = await loadGraphModule();
      if (isCurrent()) graph.activate();
    },
  },
};
let current: ViewName | null = null;
let navigationGeneration = 0;
function isViewName(value: string | undefined): value is ViewName {
  return !!value && value in VIEWS;
}

function prefersReducedMotion(): boolean {
  return typeof window.matchMedia === "function" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

type Theme = "light" | "dark";
const THEME_KEY = "sciquery-theme";
function wireTheme(): void {
  const button = $<HTMLButtonElement>("theme-toggle");
  const label = (theme: Theme): void => {
    button.ariaLabel = `Switch to ${theme === "dark" ? "light" : "dark"} theme`;
  };
  label(document.documentElement.dataset.theme === "dark" ? "dark" : "light");
  let transitioning = false;
  button.addEventListener("click", () => {
    if (transitioning) return;
    const next: Theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    const apply = (): void => {
      document.documentElement.dataset.theme = next;
      label(next);
      try {
        localStorage.setItem(THEME_KEY, next);
      } catch {
        /* private mode */
      }
    };
    const startViewTransition = document.startViewTransition?.bind(document);
    if (!startViewTransition || prefersReducedMotion()) return apply();
    const rect = button.getBoundingClientRect();
    const x = rect.left + rect.width / 2;
    const y = rect.top + rect.height / 2;
    transitioning = true;
    const transition = startViewTransition(apply);
    void transition.ready
      .then(() => {
        const r = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y));
        document.documentElement.animate(
          { clipPath: [`circle(0px at ${x}px ${y}px)`, `circle(${r}px at ${x}px ${y}px)`] },
          {
            duration: 450,
            easing: "cubic-bezier(0.2, 0, 0, 1)",
            pseudoElement: "::view-transition-new(root)",
          },
        );
      })
      .catch(() => {});
    void transition.finished.then(
      () => {
        transitioning = false;
      },
      () => {
        transitioning = false;
      },
    );
  });
}

// A CSS entrance animation replays whenever its element re-enters the render
// tree, which a hidden view does every time it is shown again — so content
// already on screen is marked settled on the way out.
const SETTLING = ".turn, .ask-result .answer-block, .ask-result .no-answer, .ask-result .error-state";
function markSettled(): void {
  document.querySelectorAll<HTMLElement>(SETTLING).forEach((node) => {
    node.classList.add("settled");
  });
}

function showView(name: ViewName): void {
  if (current === name) return;
  const firstView = current === null;
  current = name;
  const generation = ++navigationGeneration;
  try {
    history.replaceState(null, "", "#" + name);
  } catch {
    /* sandboxed */
  }
  // Everything the crossfade needs to cover happens synchronously in here; the
  // lazy Ask/Graph imports are awaited inside activate(), well after the
  // transition has captured both states, so a cold chunk never stretches it.
  const swap = (): void => {
    markSettled();
    for (const [key, view] of Object.entries(VIEWS) as Array<[ViewName, (typeof VIEWS)[ViewName]]>)
      $(view.el).hidden = key !== name;
    document.querySelectorAll<HTMLElement>(".nav-link").forEach((button) => {
      if (button.dataset.view === name) button.setAttribute("aria-current", "page");
      else button.removeAttribute("aria-current");
    });
    void VIEWS[name].activate(() => current === name && navigationGeneration === generation);
  };
  const startViewTransition = document.startViewTransition?.bind(document);
  if (firstView || !startViewTransition || prefersReducedMotion()) swap();
  else {
    document.documentElement.classList.add("view-switch");
    const transition = startViewTransition(swap);
    void transition.finished.then(
      () => document.documentElement.classList.remove("view-switch"),
      () => document.documentElement.classList.remove("view-switch"),
    );
  }
}

function wireNav(): void {
  document.querySelectorAll<HTMLElement>(".nav-link").forEach((button) => {
    button.addEventListener("click", () => {
      if (isViewName(button.dataset.view)) showView(button.dataset.view);
    });
  });
}
function wireEscape(): void {
  $("scrim").addEventListener("click", () => scrim.closeTop());
  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    if (scrim.closeTop() || current !== "graph") return;
    // One layer per press, innermost first: the graph's own typeaheads, then the
    // chain rail, the trace bar, the detail panel and any leftover emphasis —
    // graph.ts owns that order (suggestOpen / panelOpen).
    void loadGraphModule().then((graph) => {
      if (!graph.suggestOpen()) graph.panelOpen();
    });
  });
}

async function boot(): Promise<void> {
  read.init();
  digest.init();
  wireNav();
  wireTheme();
  wireEscape();
  on("open-reader", (paperId) => {
    showView("read");
    read.openPaper(paperId);
  });
  on("seed-graph", ({ paperId, title }) => {
    showView("graph");
    const generation = navigationGeneration;
    void loadGraphModule().then((graph) => {
      if (current === "graph" && navigationGeneration === generation) {
        graph.seedFrom(paperId, title);
      }
    });
  });
  on("show-ask-grow", () => {
    showView("ask");
    const fold = $<HTMLDetailsElement>("grow-fold");
    fold.open = true;
    fold.scrollIntoView({ block: "center" });
  });
  const fromHash = (location.hash || "").slice(1);
  let start: ViewName = isViewName(fromHash) ? fromHash : "read";
  if (!isViewName(fromHash)) {
    try {
      if (!(await read.preloadLibrary()).length) {
        read.forgetPreloadedLibrary();
        start = "ask";
      }
    } catch {
      /* API down: Read shows its own error state */
    }
  }
  if (current === null) showView(start);
}
void boot();
