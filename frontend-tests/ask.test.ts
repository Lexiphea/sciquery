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

// The view opens in Chat mode; everything below is about the other two, which
// share the question box and the result region.
async function startAsk(): Promise<void> {
  const ask = await import("../frontend/ask.js");
  ask.init();
  $('#ask-mode-seg button[data-ask-mode="report"]').click();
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

it("discloses the retrieval breakdown per row, and only where there is one", async () => {
  routes({
    "/search": () =>
      Response.json({
        ...SEARCH_BODY,
        results: [
          {
            paper_id: "paper-1",
            chunk_id: "c1",
            text: "First passage.",
            score: 0.81,
            score_breakdown: { dense: 0.62, sparse: 0.31, graph: -0.12 },
            explanation: "Ranked by dense similarity, confirmed by keyword overlap.",
            section: "Methods",
            page_start: 4,
            page_end: 5,
          },
          { paper_id: "paper-2", chunk_id: "c2", text: "Second passage.", score: 0.44 },
        ],
      }),
    "/papers/paper-1": () => Response.json({ paper_id: "paper-1", title: "One", authors: [] }),
    "/papers/paper-2": () => Response.json({ paper_id: "paper-2", title: "Two", authors: [] }),
  });
  await startAsk();

  $("#search-btn").click();
  await vi.waitFor(() => expect(rows().length).toBe(2));

  const fold = $(".result-row[data-paper-id='paper-1'] .retr-fold");
  expect(fold.querySelector("summary")?.textContent).toBe("How this was retrieved");
  expect(fold.querySelector(".retr-why")?.textContent).toContain("dense similarity");
  expect(fold.querySelector(".retr-loc")?.textContent).toBe("Methods · pp. 4–5");
  const labels = Array.from(fold.querySelectorAll(".chan-lbl"), (n) => n.textContent);
  expect(labels).toEqual(["dense", "sparse", "graph"]);
  // Bars are scaled to the strongest channel in the row, and a negative
  // contribution keeps its magnitude while reading as a different signal.
  const fills = Array.from(fold.querySelectorAll<HTMLElement>(".chan-fill"));
  expect(fills[0].style.width).toBe("100%");
  expect(fills[1].style.width).toBe("50%");
  expect(fills[2].classList.contains("neg")).toBe(true);
  expect(Array.from(fold.querySelectorAll(".chan-val"), (n) => n.textContent)).toEqual(["0.620", "0.310", "-0.120"]);

  // A row with no provenance gets no empty fold.
  expect(document.querySelector(".result-row[data-paper-id='paper-2'] .retr-fold")).toBeNull();
  // Degradation notices are unaffected and still render exactly once.
  expect(document.querySelectorAll(".degrade-note").length).toBe(0);
});

it("sends the venue and graph-hop controls with both search and synthesis", async () => {
  const bodies: string[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn((path: string, init?: RequestInit) => {
      bodies.push(String(init?.body));
      if (path === "/search") return Promise.resolve(Response.json({ ...SEARCH_BODY, results: [] }));
      if (path === "/synthesize/jobs") return Promise.resolve(Response.json({ job_id: "job-1" }));
      return Promise.resolve(Response.json({ status: "running" }));
    }),
  );
  await startAsk();
  $<HTMLInputElement>("#ask-venue").value = " NeurIPS ";
  $<HTMLSelectElement>("#max-hops").value = "0";

  $("#search-btn").click();
  await vi.waitFor(() => expect(bodies.length).toBe(1));
  expect(JSON.parse(bodies[0])).toMatchObject({ venue: "NeurIPS", max_hops: 0 });

  $("#ask-form").dispatchEvent(new Event("submit", { cancelable: true }));
  await vi.waitFor(() => expect(bodies.length).toBeGreaterThan(1));
  expect(JSON.parse(bodies[1])).toMatchObject({ venue: "NeurIPS", max_hops: 0 });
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

it("drops a synthesis poll that lands after a newer Ask has taken over", async () => {
  let releaseStalePoll: (response: Response) => void = () => {
    throw new Error("The first synthesis poll did not start");
  };
  let jobs = 0;
  routes({
    "/synthesize/jobs": () => Response.json({ job_id: `job-${++jobs}` }),
    "/synthesize/jobs/job-1": () =>
      new Promise<Response>((resolve) => {
        releaseStalePoll = resolve;
      }),
    "/synthesize/jobs/job-1/cancel": () => Response.json({ status: "cancelled" }),
    "/synthesize/jobs/job-2": () => Response.json({ status: "running" }),
    "/search": () => new Promise<Response>(() => {}),
  });
  await startAsk();

  const asked = (path: string) => vi.mocked(fetch).mock.calls.some(([called]) => called === path);
  $("#ask-form").dispatchEvent(new Event("submit", { cancelable: true }));
  await vi.waitFor(() => expect(asked("/synthesize/jobs/job-1")).toBe(true));

  // A Search takeover cancels the Ask — and frees the Ask button — while that
  // first poll is still in flight.
  $("#search-btn").click();
  await vi.waitFor(() => expect($<HTMLButtonElement>("#ask-btn").disabled).toBe(false));

  // The user asks again before the old poll resolves.
  $("#ask-form").dispatchEvent(new Event("submit", { cancelable: true }));
  await vi.waitFor(() => expect(asked("/synthesize/jobs/job-2")).toBe(true));
  expect($<HTMLButtonElement>("#ask-btn").disabled).toBe(true);

  releaseStalePoll(
    Response.json({ status: "completed", result: { answer: "Stale answer.", sources: [], claims: [] } }),
  );
  await new Promise((resolve) => setTimeout(resolve, 0));
  await new Promise((resolve) => setTimeout(resolve, 0));

  // The stale run owns nothing: not the region, not the busy state, not Cancel.
  expect($("#ask-result").textContent).not.toContain("Stale answer.");
  expect($<HTMLButtonElement>("#ask-btn").disabled).toBe(true);
  expect(document.querySelector("#ask-result .btn.ghost")).not.toBeNull();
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
