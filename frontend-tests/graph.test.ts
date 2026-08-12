import { readFileSync } from "node:fs";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { init as initGraph } from "../frontend/graph.js";

let init: typeof initGraph;
const shell = readFileSync("src/sciquery/api/static/index.html", "utf8");

function element<T extends Element>(selector: string): T {
  const found = document.querySelector<T>(selector);
  if (!found) throw new Error(`Missing test element: ${selector}`);
  return found;
}

function setup(): void {
  document.documentElement.innerHTML = shell;
}

describe("graph controls", () => {
  beforeEach(async () => {
    vi.resetModules();
    ({ init } = await import("../frontend/graph.js"));
    vi.stubGlobal(
      "fetch",
      vi.fn(() => new Promise<Response>(() => undefined)),
    );
    setup();
  });

  it("resets edge filters, confidence, seed, and requests the static overview URL", () => {
    init();
    element<HTMLElement>("#graph-cites-chip").setAttribute("aria-pressed", "false");
    element<HTMLElement>("#graph-sem-chip").setAttribute("aria-pressed", "false");
    element<HTMLInputElement>("#graph-conf").value = "0.8";
    element<HTMLInputElement>("#graph-seed-input").value = "A seeded paper";

    element<HTMLElement>("#graph-reset").click();

    expect(element("#graph-cites-chip").getAttribute("aria-pressed")).toBe("true");
    expect(element("#graph-sem-chip").getAttribute("aria-pressed")).toBe("true");
    expect(element<HTMLInputElement>("#graph-conf").value).toBe("0");
    expect(element("#graph-conf-val").textContent).toBe("0.00");
    expect(element<HTMLInputElement>("#graph-seed-input").value).toBe("");
    expect(fetch).toHaveBeenCalledWith(
      "/graph/explore?edge_types=both&depth=1&min_confidence=0&limit=150",
      expect.objectContaining({ method: "GET" }),
    );
  });

  it("reports a failed seed search instead of leaving stale suggestions up", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(() => Promise.reject(new TypeError("connection refused"))),
    );
    init();
    const input = element<HTMLInputElement>("#graph-seed-input");
    const box = element<HTMLElement>("#graph-suggest");
    box.innerHTML = "<button>a stale hit</button>";
    box.hidden = false;

    input.value = "attention";
    input.dispatchEvent(new Event("input"));
    await new Promise((resolve) => setTimeout(resolve, 320));

    expect(box.hidden).toBe(false);
    expect(box.querySelectorAll("button")).toHaveLength(0);
    expect(box.textContent).toContain("search unavailable");
  });

  // The trace bar is a layer of the graph, so Esc must unwind it — after the
  // chain rail it produced, and before the detail panel underneath.
  it("dismisses the trace bar on Esc once the chain rail is already gone", async () => {
    const graph = await import("../frontend/graph.js");
    graph.init();
    element<HTMLElement>("#graph-trace-toggle").click();

    expect(graph.panelOpen()).toBe(true);
    expect(element<HTMLElement>("#graph-trace-bar").hidden).toBe(true);
    expect(graph.panelOpen()).toBe(false); // nothing left to unwind
  });
});

// The traced chain runs across the corpus; the canvas holds one slice of it, and
// only citations carry provenance.
describe("claim chain on the canvas", () => {
  const SLICE = {
    nodes: [{ paper_id: "p1" }, { paper_id: "p2" }, { paper_id: "p3" }],
    edges: [
      { source: "p1", target: "p2", type: "citation" },
      { source: "p1", target: "p2", type: "semantic", confidence: 0.9 },
      { source: "p2", target: "p3", type: "semantic", confidence: 0.8 },
    ],
    clusters: [],
  };
  // p1 → p2 → p3 → p4: the first hop is a citation the slice has, the second is
  // one the slice only knows as a resemblance, and the last leaves the slice.
  const hop = (from: string, to: string) => ({
    citing: { paper_id: from, title: from },
    cited: { paper_id: to, title: to },
    direction: "forward",
    context_sentence: "As shown previously.",
  });
  const CHAIN = {
    from_paper_id: "p1",
    to_paper_id: "p4",
    reachable: true,
    direction: "forward",
    hop_count: 3,
    max_hops: 6,
    path: ["p1", "p2", "p3", "p4"],
    hops: [hop("p1", "p2"), hop("p2", "p3"), hop("p3", "p4")],
  };

  beforeEach(() => {
    vi.resetModules();
    setup();
    // The canvas asks the viewport about itself (label declutter, reduced motion).
    window.matchMedia = vi.fn().mockReturnValue({
      matches: false,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    });
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        const body = url.startsWith("/graph/path") ? CHAIN : url.startsWith("/graph/explore") ? SLICE : null;
        if (!body) return Promise.reject(new Error(`Unexpected request: ${url}`));
        return Promise.resolve(
          new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } }),
        );
      }),
    );
  });

  it("paints the on-slice citation hops only, and says how much of the chain is in view", async () => {
    const graph = await import("../frontend/graph.js");
    const trace = await import("../frontend/trace.js");
    graph.init();
    graph.activate();
    await new Promise((resolve) => setTimeout(resolve, 80)); // rAF, then the slice

    trace.setEndpoint("from", { id: "p1", title: "p1" });
    trace.setEndpoint("to", { id: "p4", title: "p4" });
    await trace.run();

    // Only p1–p2 qualifies: the semantic edge over that same pair, and the p2–p3
    // hop the slice has only as a resemblance, are not provenance.
    expect(document.querySelectorAll("line.glink.citation.path-edge")).toHaveLength(1);
    expect(document.querySelectorAll("line.glink.semantic.path-edge")).toHaveLength(0);
    // p4 is off-slice; the three papers that are here still light up.
    expect(document.querySelectorAll("g.gnode.path-node")).toHaveLength(3);
    expect(element("#graph-trace-panel .trace-visible").textContent).toBe(
      "3 of 4 chain papers are in the current graph view.",
    );
  });

  it("narrows the highlight and restates the count when a filter drops a chain paper", async () => {
    const graph = await import("../frontend/graph.js");
    const trace = await import("../frontend/trace.js");
    graph.init();
    graph.activate();
    await new Promise((resolve) => setTimeout(resolve, 80));

    trace.setEndpoint("from", { id: "p1", title: "p1" });
    trace.setEndpoint("to", { id: "p4", title: "p4" });
    await trace.run();

    // Semantic edges off: p3's only link goes with them, so it leaves the slice
    // for the tray and the rail has to say so.
    element<HTMLElement>("#graph-sem-chip").click();

    expect(document.querySelectorAll("g.gnode.path-node")).toHaveLength(2);
    expect(document.querySelectorAll("line.glink.path-edge")).toHaveLength(1);
    expect(element("#graph-trace-panel .trace-visible").textContent).toBe(
      "2 of 4 chain papers are in the current graph view.",
    );
  });
});

// The Cites tab is where the corpus admits what it does not have. A reference
// that names an arXiv id can be fixed from there; one that names nothing must
// not pretend otherwise.
describe("adding a cited paper from arXiv", () => {
  // Two connected papers: a lone node would be filed in the unconnected tray
  // instead of drawn on the canvas, and there would be nothing to click.
  const SLICE = {
    nodes: [
      { paper_id: "p1", title: "Seed paper" },
      { paper_id: "p2", title: "Other paper" },
    ],
    edges: [{ source: "p1", target: "p2", type: "citation" }],
    clusters: [],
  };
  const CITATIONS = [
    { cited_paper_id: null, normalized_title: "Attention Is All You Need", year: 2017, arxiv_id: "1706.03762" },
    { cited_paper_id: null, normalized_title: "An unfindable tech report", year: 1998, arxiv_id: null },
  ];
  let ingest: (() => Response) | null = null;

  const routes = (url: string): unknown => {
    if (url.startsWith("/graph/explore")) return SLICE;
    if (url.endsWith("/citations")) return CITATIONS;
    if (url.endsWith("/cited-by")) return [];
    if (url.includes("/neighbors")) return [];
    if (url.startsWith("/papers/")) return { authors: [], year: 2020 };
    return null;
  };

  async function openPanel(): Promise<void> {
    const graph = await import("../frontend/graph.js");
    graph.init();
    graph.activate();
    await new Promise((resolve) => setTimeout(resolve, 80));
    // Selecting a node pans it to centre, and d3-zoom sizes that pan off the
    // SVG's animated width/height — which jsdom does not implement.
    const svg = element<SVGSVGElement>("#graph-svg");
    for (const [axis, value] of [["width", 900] as const, ["height", 600] as const]) {
      Object.defineProperty(svg, axis, { value: { baseVal: { value } }, configurable: true });
    }
    element<HTMLElement>("g.gnode").dispatchEvent(new MouseEvent("click", { bubbles: true }));
    await new Promise((resolve) => setTimeout(resolve, 20));
  }

  const cards = () => document.querySelectorAll<HTMLElement>('.gp-tabpanel[data-tab="cites"] .gp-card');

  beforeEach(() => {
    vi.resetModules();
    setup();
    ingest = null;
    window.matchMedia = vi.fn().mockReturnValue({
      matches: false,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    });
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        if (url === "/ingest/arxiv" && ingest) return Promise.resolve(ingest());
        const body = routes(url);
        if (!body) return Promise.reject(new Error(`Unexpected request: ${url}`));
        return Promise.resolve(
          new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } }),
        );
      }),
    );
  });

  it("offers the add only on the row whose reference carries an arXiv id", async () => {
    await openPanel();

    const [withId, withoutId] = cards();
    expect(withId.querySelector(".gp-add")?.textContent).toBe("add from arXiv");
    expect(withoutId.querySelector(".gp-add")).toBeNull();
    expect(withoutId.querySelector(".gp-tag")?.textContent).toBe("not in library");
  });

  it("sends the arXiv id, then turns the row into a live cross-reference", async () => {
    const { on } = await import("../frontend/bus.js");
    let libraryChanges = 0;
    on("library-changed", () => libraryChanges++);
    ingest = () =>
      new Response(JSON.stringify({ paper_id: "p9", created: true }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    await openPanel();

    const card = cards()[0];
    const add = card.querySelector<HTMLButtonElement>(".gp-add")!;
    add.click();
    expect(add.textContent).toContain("downloading");
    await new Promise((resolve) => setTimeout(resolve, 20));

    expect(fetch).toHaveBeenCalledWith(
      "/ingest/arxiv",
      expect.objectContaining({ method: "POST", body: JSON.stringify({ arxiv_id: "1706.03762" }) }),
    );
    expect(card.classList.contains("xref")).toBe(true);
    expect(card.querySelector(".gp-tag")?.textContent).toBe("in library");
    expect(card.querySelector(".gp-card-title")?.tagName).toBe("BUTTON");
    expect([...card.querySelectorAll(".gp-mini")].map((b) => b.textContent)).toEqual(["Show in graph", "Reader"]);
    expect(libraryChanges).toBe(1);
    expect(element("#toast").textContent).toContain("Added from arXiv");
  });

  it("keeps the row addable and says why when the ingestion fails", async () => {
    ingest = () =>
      new Response(JSON.stringify({ detail: "Fetching this paper from arXiv failed; nothing was added." }), {
        status: 502,
        headers: { "Content-Type": "application/json" },
      });
    await openPanel();

    const card = cards()[0];
    card.querySelector<HTMLButtonElement>(".gp-add")!.click();
    await new Promise((resolve) => setTimeout(resolve, 20));

    const chip = card.querySelector<HTMLButtonElement>(".gp-add")!;
    expect(chip.disabled).toBe(false);
    expect(chip.textContent).toBe("add from arXiv");
    expect(chip.classList.contains("busy")).toBe(false);
    expect(card.classList.contains("plain")).toBe(true);
    expect(element("#toast").textContent).toContain("Fetching this paper from arXiv failed");
  });
});
