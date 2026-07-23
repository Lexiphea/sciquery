import { readFileSync } from "node:fs";
import { beforeEach, expect, it, vi } from "vitest";

const shell = readFileSync("src/sciquery/api/static/index.html", "utf8");

type Route = (path: string) => Response | Promise<Response>;

beforeEach(() => {
  vi.resetModules();
  document.documentElement.innerHTML = shell;
  window.requestAnimationFrame = (callback) => window.setTimeout(callback, 0);
});

function routes(table: Record<string, Route>): void {
  vi.stubGlobal(
    "fetch",
    vi.fn((path: string, init?: RequestInit) => {
      const route = table[path];
      if (!route) return Promise.reject(new Error(`Unexpected request: ${path}`));
      const response = Promise.resolve(route(path));
      const signal = init?.signal;
      if (!signal) return response;
      // Mirror the real fetch: an aborted request rejects.
      return new Promise<Response>((resolve, reject) => {
        const fail = () => reject(new DOMException("Aborted", "AbortError"));
        if (signal.aborted) fail();
        else signal.addEventListener("abort", fail);
        response.then(resolve, reject);
      });
    }),
  );
}

async function startAsk(): Promise<void> {
  const ask = await import("../frontend/ask.js");
  ask.init();
  $<HTMLInputElement>("#ask-query").value = "graph retrieval";
}

function $<T extends HTMLElement = HTMLElement>(selector: string): T {
  const node = document.querySelector<T>(selector);
  if (!node) throw new Error(`Ask fixture is missing ${selector}`);
  return node;
}

function rows(): HTMLElement[] {
  return Array.from(document.querySelectorAll<HTMLElement>(".result-row"));
}

const SEARCH_BODY = {
  query: "graph retrieval",
  mode: "hybrid",
  operating_mode: "balanced",
  results: [
    { paper_id: "paper-1", chunk_id: "c1", text: "First passage.", score: 0.81 },
    { paper_id: "paper-2", chunk_id: "c2", text: "Second passage.", score: 0.44 },
  ],
};

it("shows a skeleton title until metadata lands, and a marked id when it never does", async () => {
  let releasePaper: (response: Response) => void = () => {
    throw new Error("Metadata request did not start");
  };
  routes({
    "/search": () => Response.json(SEARCH_BODY),
    "/papers/paper-1": () =>
      new Promise<Response>((resolve) => {
        releasePaper = resolve;
      }),
    "/papers/paper-2": () => Response.json({ detail: "Paper not found" }, { status: 404 }),
  });
  await startAsk();

  $("#search-btn").click();
  await vi.waitFor(() => expect(rows().length).toBe(2));

  const pending = $(".result-row[data-paper-id='paper-1'] .r-title");
  expect(pending.getAttribute("aria-busy")).toBe("true");
  expect(pending.querySelector(".skeleton-line")).not.toBeNull();
  // The raw id must never masquerade as the title.
  expect(pending.textContent).toBe("");
  expect(rows()[0].querySelector(".r-sub")).toBeNull();

  // The failed row falls back to the id in mono, labelled as unavailable.
  const failed = $(".result-row[data-paper-id='paper-2'] .r-title");
  await vi.waitFor(() => expect(failed.textContent).toBe("paper-2"));
  expect(failed.classList.contains("raw-id")).toBe(true);
  expect(failed.hasAttribute("aria-busy")).toBe(false);
  expect($(".result-row[data-paper-id='paper-2'] .r-note").textContent).toBe("metadata unavailable");

  releasePaper(
    Response.json({ paper_id: "paper-1", title: "Graph-expanded retrieval", authors: ["A. Author"], year: 2024 }),
  );
  await vi.waitFor(() => expect(pending.textContent).toBe("Graph-expanded retrieval"));
  expect(pending.classList.contains("raw-id")).toBe(false);
  expect(pending.querySelector(".skeleton-line")).toBeNull();
  expect($(".result-row[data-paper-id='paper-1'] .r-sub").textContent).toContain("A. Author");
});

it("fetches each paper's metadata once, however many rows ask for it", async () => {
  const meta = Response.json({ paper_id: "paper-1", title: "Once only", authors: [] });
  routes({
    "/search": () =>
      Response.json({
        ...SEARCH_BODY,
        results: [
          { paper_id: "paper-1", chunk_id: "c1", text: "One.", score: 0.8 },
          { paper_id: "paper-1", chunk_id: "c2", text: "Two.", score: 0.7 },
        ],
      }),
    "/papers/paper-1": () => meta.clone(),
  });
  await startAsk();

  $("#search-btn").click();
  await vi.waitFor(() => {
    const titles = Array.from(document.querySelectorAll<HTMLElement>(".r-title"));
    expect(titles.length).toBe(2);
    expect(titles.every((title) => title.textContent === "Once only")).toBe(true);
  });
  const calls = vi.mocked(fetch).mock.calls.filter(([path]) => path === "/papers/paper-1");
  expect(calls.length).toBe(1);
});

it("states retrieval degradations above the results", async () => {
  routes({
    "/search": () =>
      Response.json({
        ...SEARCH_BODY,
        results: [],
        diagnostics: { degradations: ["reranker_unavailable", "dense_channel_failed", "novel_code"] },
      }),
  });
  await startAsk();

  $("#search-btn").click();
  await vi.waitFor(() => expect(document.querySelector(".degrade-note")).not.toBeNull());
  const note = $(".degrade-note").textContent || "";
  expect(note).toContain("reranker unavailable — results are fusion-only");
  expect(note).toContain("dense channel failed");
  expect(note).toContain("novel_code");
});

it("keeps Ask usable while a search runs, and cancels the search on demand", async () => {
  let releaseSearch: (response: Response) => void = () => {
    throw new Error("Search did not start");
  };
  routes({
    "/search": () =>
      new Promise<Response>((resolve) => {
        releaseSearch = resolve;
      }),
  });
  await startAsk();

  $("#search-btn").click();
  await vi.waitFor(() => expect($<HTMLButtonElement>("#search-btn").disabled).toBe(true));
  expect($<HTMLButtonElement>("#ask-btn").disabled).toBe(false);
  expect($("#search-btn").getAttribute("aria-busy")).toBe("true");

  $<HTMLButtonElement>(".quiet-cancel").click();
  await vi.waitFor(() => expect($<HTMLButtonElement>("#search-btn").disabled).toBe(false));
  expect($("#ask-result").textContent).toContain("Search cancelled.");
  releaseSearch(Response.json(SEARCH_BODY));
});

it("keeps Search usable while a synthesis runs", async () => {
  routes({
    "/synthesize/jobs": () => Response.json({ job_id: "job-1" }),
    "/synthesize/jobs/job-1": () => Response.json({ status: "running" }),
  });
  await startAsk();

  $("#ask-form").dispatchEvent(new Event("submit", { cancelable: true }));
  await vi.waitFor(() => expect($<HTMLButtonElement>("#ask-btn").disabled).toBe(true));
  expect($<HTMLButtonElement>("#search-btn").disabled).toBe(false);

  // Cancelling releases only the Ask button.
  $<HTMLButtonElement>("#ask-result .btn.ghost").click();
  await vi.waitFor(() => expect($<HTMLButtonElement>("#ask-btn").disabled).toBe(false));
  expect($("#ask-result").textContent).toContain("Synthesis cancelled.");
});
