import { readFileSync } from "node:fs";
import { beforeEach, expect, it, vi } from "vitest";
import type { TraceHost } from "../frontend/trace.js";

const shell = readFileSync("src/sciquery/api/static/index.html", "utf8");

let fetchMock: ReturnType<typeof vi.fn>;
// A canvas that shows the whole chain unless a test says otherwise.
const wholeChain = (ids: string[] | null) => (ids ? ids.length : 0);
const host = {
  highlightPath: vi.fn(wholeChain),
  railChanged: vi.fn(),
  closeDetail: vi.fn(),
  reveal: vi.fn(),
} satisfies TraceHost;

beforeEach(() => {
  vi.resetModules();
  document.documentElement.innerHTML = shell;
  host.highlightPath = vi.fn(wholeChain);
  host.railChanged = vi.fn();
  host.closeDetail = vi.fn();
  host.reveal = vi.fn();
});

function $<T extends HTMLElement = HTMLElement>(selector: string): T {
  const node = document.querySelector<T>(selector);
  if (!node) throw new Error(`Trace fixture is missing ${selector}`);
  return node;
}
function all(selector: string): HTMLElement[] {
  return Array.from(document.querySelectorAll<HTMLElement>(selector));
}
function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}
/** Route by path; anything unrouted rejects, so a stray request is a failure. */
function routes(table: Record<string, () => Response>): void {
  fetchMock = vi.fn((input: RequestInfo | URL) => {
    const path = String(input);
    const route = table[path];
    if (!route) return Promise.reject(new Error(`Unexpected request: ${path}`));
    return Promise.resolve(route());
  });
  vi.stubGlobal("fetch", fetchMock);
}
const flush = () => new Promise((resolve) => setTimeout(resolve, 0));

async function startTrace() {
  const trace = await import("../frontend/trace.js");
  trace.init(host);
  return trace;
}
/** Name both endpoints without going through the typeahead. */
async function traceBetween(fromId: string, toId: string) {
  const trace = await startTrace();
  trace.setEndpoint("from", { id: fromId, title: "Attention is all you need" });
  trace.setEndpoint("to", { id: toId, title: "A survey of graph retrieval" });
  return trace;
}

// A three-paper chain: one hop citing forward with a quoted sentence, one hop
// whose citation points back up the chain and which has no extracted sentence.
const CHAIN = {
  from_paper_id: "p1",
  to_paper_id: "p3",
  reachable: true,
  direction: "mixed",
  hop_count: 2,
  max_hops: 6,
  path: ["p1", "p2", "p3"],
  hops: [
    {
      citing: { paper_id: "p1", title: "Attention is all you need", year: 2017 },
      cited: { paper_id: "p2", title: "Neural machine translation", year: 2014 },
      direction: "forward",
      citation_id: "c1",
      context_sentence: "Prior sequence models rely on recurrence, which precludes parallelisation.",
      section_name: "Introduction",
      intent: "contradiction",
      resolution_confidence: 0.91,
      other_citations: 2,
    },
    {
      citing: { paper_id: "p3", title: "A survey of graph retrieval", year: 2024 },
      cited: { paper_id: "p2", title: "Neural machine translation", year: 2014 },
      direction: "reverse",
      citation_id: null,
      context_sentence: null,
      section_name: null,
      intent: null,
      resolution_confidence: null,
      other_citations: 0,
    },
  ],
};
const UNREACHABLE = {
  from_paper_id: "p1",
  to_paper_id: "p3",
  reachable: false,
  direction: null,
  hop_count: 0,
  max_hops: 6,
  path: [],
  hops: [],
};

it("renders the chain: a card per paper, and a hop that quotes the citing sentence", async () => {
  routes({ "/graph/path?from=p1&to=p3&max_hops=6": () => json(CHAIN) });
  const trace = await traceBetween("p1", "p3");
  await trace.run();
  await flush();

  expect($("#graph-trace-panel").hidden).toBe(false);
  expect(all(".chain-node .cn-title").map((node) => node.textContent)).toEqual([
    "Attention is all you need",
    "Neural machine translation",
    "A survey of graph retrieval",
  ]);
  expect(all(".chain-node.from .cn-role")).toHaveLength(1);
  expect(all(".chain-node.to .cn-role")).toHaveLength(1);
  expect($(".chain-node .cn-year").textContent).toBe("2017");
  expect(all(".chain-hop")).toHaveLength(2);

  // The forward hop: the citation runs down the chain, and the sentence leads.
  const forward = $(".hop.forward");
  expect(forward.querySelector(".hop-rel")?.textContent).toBe("cites");
  expect(forward.querySelector(".hop-arrow")?.textContent).toBe("↓");
  expect(forward.querySelector(".hop-quote")?.textContent).toContain("precludes parallelisation");
  expect(forward.querySelector(".hop-attr")?.textContent).toContain("Attention is all you need");
  expect(forward.querySelector(".hop-sec")?.textContent).toBe("Introduction");
  expect(forward.querySelector(".tag.intent.bad")?.textContent).toBe("contradiction");
  expect(forward.querySelector(".hop-conf")?.textContent).toBe("match 91%");
  expect(forward.querySelector(".hop-more")?.textContent).toBe("+2 more citations");
  expect(forward.querySelector(".hop-void")).toBeNull();

  // The reverse hop: the citation points back up the chain, and says so.
  const reverse = $(".hop.reverse");
  expect(reverse.querySelector(".hop-rel")?.textContent).toBe("is cited by");
  expect(reverse.querySelector(".hop-arrow")?.textContent).toBe("↑");

  expect(host.highlightPath).toHaveBeenLastCalledWith(["p1", "p2", "p3"]);

  // A card is a door back to the canvas.
  all(".chain-node .cn-title")[1].click();
  expect(host.reveal).toHaveBeenCalledWith("p2", "Neural machine translation");
});

it("states a hop with no extracted sentence rather than drawing an empty quote", async () => {
  routes({ "/graph/path?from=p1&to=p3&max_hops=6": () => json(CHAIN) });
  const trace = await traceBetween("p1", "p3");
  await trace.run();
  await flush();

  const voids = all(".hop-void");
  expect(voids).toHaveLength(1);
  expect(voids[0].textContent).toContain("no sentence was extracted");
  // Muted honesty, not a failure.
  expect(all(".error-state")).toHaveLength(0);
  expect($(".hop.reverse").querySelector(".hop-quote")).toBeNull();
  // Nothing to open when there is only the one citation row.
  expect($(".hop.reverse").querySelector(".hop-more")).toBeNull();
});

it("treats an unreachable pair as an answer, with the hop control to go deeper", async () => {
  routes({ "/graph/path?from=p1&to=p3&max_hops=6": () => json(UNREACHABLE) });
  const trace = await traceBetween("p1", "p3");
  await trace.run();
  await flush();

  expect($(".trace-body .state-quiet").textContent).toBe("No citation path connects these papers within 6 hops.");
  expect(document.querySelector(".chain")).toBeNull();
  expect(document.querySelector(".error-state")).toBeNull();
  expect($<HTMLSelectElement>(".trace-deeper select").value).toBe("6");
  expect(host.highlightPath).toHaveBeenLastCalledWith(null);
});

it("retries deeper when the hop control changes, and renders the chain it finds", async () => {
  routes({
    "/graph/path?from=p1&to=p3&max_hops=6": () => json(UNREACHABLE),
    "/graph/path?from=p1&to=p3&max_hops=10": () => json({ ...CHAIN, max_hops: 10 }),
  });
  const trace = await traceBetween("p1", "p3");
  await trace.run();
  await flush();

  const deeper = $<HTMLSelectElement>(".trace-deeper select");
  deeper.value = "10";
  deeper.dispatchEvent(new Event("change"));
  await flush();

  expect(fetchMock).toHaveBeenCalledTimes(2);
  expect(fetchMock.mock.calls[1][0]).toBe("/graph/path?from=p1&to=p3&max_hops=10");
  expect(all(".chain-hop")).toHaveLength(2);
  expect(document.querySelector(".trace-deeper")).toBeNull();
});

it("reports an unknown paper inline, with the API's own detail", async () => {
  routes({
    "/graph/path?from=nope&to=p3&max_hops=6": () => json({ detail: "Unknown paper: nope" }, 404),
  });
  const trace = await traceBetween("nope", "p3");
  await trace.run();
  await flush();

  const error = $(".trace-body .error-state");
  expect(error.textContent).toContain("Could not trace a path.");
  expect(error.textContent).toContain("Unknown paper: nope");
  expect(document.querySelector(".chain")).toBeNull();
  expect($("#graph-trace-panel").hasAttribute("aria-busy")).toBe(false);
});

it("picks both endpoints through the shared paper typeahead and traces once both are named", async () => {
  routes({
    "/papers?limit=8&query=attention": () => json([{ paper_id: "p1", title: "Attention is all you need", year: 2017 }]),
    "/papers?limit=8&query=survey": () => json([{ paper_id: "p3", title: "A survey of graph retrieval", year: 2024 }]),
    "/graph/path?from=p1&to=p3&max_hops=6": () => json(CHAIN),
  });
  await startTrace();
  $("#graph-trace-toggle").click();
  expect($("#graph-trace-bar").hidden).toBe(false);

  await pick("from", "attention");
  expect($<HTMLButtonElement>("#trace-run").disabled).toBe(true); // one endpoint is not a chain
  await pick("to", "survey");
  await flush();

  expect(all(".chain-node")).toHaveLength(3);
  expect(fetchMock).toHaveBeenCalledWith("/graph/path?from=p1&to=p3&max_hops=6", expect.objectContaining({}));
});

// The detail panel shows one button whose label is the endpoint it will fill.
it("names the endpoint the detail panel's trace action fills, then traces", async () => {
  routes({ "/graph/path?from=p1&to=p3&max_hops=6": () => json(CHAIN) });
  const trace = await startTrace();

  const start = trace.traceAction({ id: "p1", title: "Attention is all you need" }, null);
  expect(start.label).toBe("Trace from here");
  start.run();
  expect($("#graph-trace-bar").hidden).toBe(false);
  expect($<HTMLInputElement>("#trace-from-input").value).toBe("Attention is all you need");
  expect(document.querySelector(".chain")).toBeNull(); // one endpoint is not a chain yet

  const destination = trace.traceAction({ id: "p3", title: "A survey of graph retrieval" }, null);
  expect(destination.label).toBe("Trace to here");
  destination.run();
  await flush();

  expect(all(".chain-node")).toHaveLength(3);
  expect(host.closeDetail).toHaveBeenCalled(); // the rail shows one thing
});

it("traces from the graph's seed when the panel has one", async () => {
  routes({ "/graph/path?from=p1&to=p3&max_hops=6": () => json(CHAIN) });
  const trace = await startTrace();

  const action = trace.traceAction(
    { id: "p3", title: "A survey of graph retrieval" },
    { id: "p1", title: "Attention is all you need" },
  );
  expect(action.label).toBe("Trace from seed");
  action.run();
  await flush();

  expect(fetchMock).toHaveBeenCalledWith(
    "/graph/path?from=p1&to=p3&max_hops=6",
    expect.objectContaining({ method: "GET" }),
  );
  expect(all(".chain-hop")).toHaveLength(2);
});

// Trace endpoints are corpus-wide while the canvas holds a slice, so a chain
// that only partly lands must say so instead of leaving the reader hunting for
// a highlight that was never drawn.
it("states how much of the chain the graph view is showing, and stays quiet when all of it is", async () => {
  routes({ "/graph/path?from=p1&to=p3&max_hops=6": () => json(CHAIN) });
  host.highlightPath = vi.fn(() => 2);
  const trace = await traceBetween("p1", "p3");
  await trace.run();
  await flush();

  expect($(".trace-sub .trace-visible").textContent).toBe("2 of 3 chain papers are in the current graph view.");
  expect(all(".chain-node")).toHaveLength(3); // the chain itself is still whole

  // The slice moved under the chain (a filter, a reseed) — the graph says so.
  trace.chainVisibilityChanged(0);
  expect($(".trace-sub .trace-visible").textContent).toBe(
    "None of the chain's 3 papers are in the current graph view.",
  );
  trace.chainVisibilityChanged(3);
  expect(document.querySelector(".trace-visible")).toBeNull(); // nothing to caveat
});

it("drops the visibility line with the rail, so a closed chain leaves no count behind", async () => {
  routes({ "/graph/path?from=p1&to=p3&max_hops=6": () => json(CHAIN) });
  host.highlightPath = vi.fn(() => 1);
  const trace = await traceBetween("p1", "p3");
  await trace.run();
  await flush();
  expect(document.querySelector(".trace-visible")).not.toBeNull();

  expect(trace.closePanel()).toBe(true);
  trace.chainVisibilityChanged(1);
  expect(document.querySelector(".trace-visible")).toBeNull();
});

it("dismisses the bar without forgetting the endpoints, and reports when there was nothing to dismiss", async () => {
  const trace = await startTrace();
  trace.setEndpoint("from", { id: "p1", title: "Attention is all you need" });
  $("#graph-trace-toggle").click();
  expect($("#graph-trace-bar").hidden).toBe(false);

  expect(trace.closeBar()).toBe(true);
  expect($("#graph-trace-bar").hidden).toBe(true);
  expect($("#graph-trace-toggle").getAttribute("aria-expanded")).toBe("false");
  expect($<HTMLInputElement>("#trace-from-input").value).toBe("Attention is all you need");
  expect(trace.closeBar()).toBe(false);
});

async function pick(which: "from" | "to", query: string): Promise<void> {
  const input = $<HTMLInputElement>(`#trace-${which}-input`);
  input.value = query;
  input.dispatchEvent(new Event("input"));
  await new Promise((resolve) => setTimeout(resolve, 320)); // past the typeahead debounce
  $<HTMLButtonElement>(`#trace-${which}-suggest button`).click();
}
