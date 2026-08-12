import { readFileSync } from "node:fs";
import { beforeEach, expect, it, vi } from "vitest";

const shell = readFileSync("src/sciquery/api/static/index.html", "utf8");

type Route = (path: string) => Response | Promise<Response>;

function memoryStorage(): Storage {
  const entries = new Map<string, string>();
  return {
    get length() {
      return entries.size;
    },
    clear: () => entries.clear(),
    getItem: (key) => entries.get(key) ?? null,
    key: (index) => [...entries.keys()][index] ?? null,
    removeItem: (key) => entries.delete(key),
    setItem: (key, value) => entries.set(key, value),
  };
}

beforeEach(() => {
  vi.resetModules();
  vi.stubGlobal("localStorage", memoryStorage());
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
    // paper-1 comes back at rank 1 and again at rank 3, so it keeps two rows.
    "/search": () =>
      Response.json({
        ...SEARCH_BODY,
        results: [
          { paper_id: "paper-1", chunk_id: "c1", text: "One.", score: 0.8 },
          { paper_id: "paper-2", chunk_id: "c2", text: "Two.", score: 0.7 },
          { paper_id: "paper-1", chunk_id: "c3", text: "Three.", score: 0.6 },
        ],
      }),
    "/papers/paper-1": () => meta.clone(),
    "/papers/paper-2": () => Response.json({ paper_id: "paper-2", title: "Other", authors: [] }),
  });
  await startAsk();

  $("#search-btn").click();
  await vi.waitFor(() => {
    const titles = Array.from(document.querySelectorAll<HTMLElement>(".r-title"), (t) => t.textContent);
    expect(titles).toEqual(["Once only", "Other", "Once only"]);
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
  // Section and page are the quote's attribution now, so the fold does not
  // repeat them underneath it.
  expect($(".result-row[data-paper-id='paper-1'] .p-where").textContent).toBe("Methods · pp. 4–5");
  expect(fold.querySelector(".retr-loc")).toBeNull();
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

it("quotes each passage, and gathers a paper's adjacent hits under one header", async () => {
  routes({
    "/search": () =>
      Response.json({
        ...SEARCH_BODY,
        results: [
          {
            paper_id: "paper-1",
            chunk_id: "c1",
            text: "Graph expansion\n  lifts recall.",
            score: 0.81,
            section: "Results",
            page_start: 7,
          },
          {
            paper_id: "paper-1",
            chunk_id: "c2",
            text: "Recall gains taper past two hops.",
            score: 0.62,
            section: "Discussion",
            page_start: 9,
            page_end: 10,
          },
          { paper_id: "paper-2", chunk_id: "c3", text: "A single hit.", score: 0.4 },
        ],
      }),
    "/papers/paper-1": () => Response.json({ paper_id: "paper-1", title: "Hops", authors: [] }),
    "/papers/paper-2": () => Response.json({ paper_id: "paper-2", title: "Alone", authors: [] }),
  });
  await startAsk();

  $("#search-btn").click();
  // Two papers, three passages — and the ranking order is untouched.
  await vi.waitFor(() => expect(rows().length).toBe(2));
  expect(rows().map((row) => row.dataset.paperId)).toEqual(["paper-1", "paper-2"]);
  expect($(".rule-label .meta").textContent).toContain("3 passages · 2 papers");

  const grouped = rows()[0];
  expect(grouped.querySelectorAll(".r-title").length).toBe(1);
  expect(grouped.querySelector(".r-count")?.textContent).toBe("2 passages");
  // The head score is the paper's best; each quote still carries its own.
  expect(grouped.querySelector(".r-score")?.textContent).toBe("0.810");
  const quotes = Array.from(grouped.querySelectorAll<HTMLElement>(".p-quote"), (q) => q.textContent);
  // The chunk's ragged line breaks are folded so the quote reads as prose.
  expect(quotes).toEqual(["Graph expansion lifts recall.", "Recall gains taper past two hops."]);
  const where = Array.from(grouped.querySelectorAll<HTMLElement>(".p-where"), (w) => w.textContent);
  expect(where).toEqual(["Results · p. 7", "Discussion · pp. 9–10"]);
  expect(Array.from(grouped.querySelectorAll<HTMLElement>(".p-score"), (s) => s.textContent)).toEqual([
    "0.810",
    "0.620",
  ]);

  // A lone hit needs no count, and no per-passage score to restate the head's.
  const single = rows()[1];
  expect(single.querySelector(".r-count")).toBeNull();
  expect(single.querySelector(".p-score")).toBeNull();
  expect(single.querySelector(".p-quote")?.textContent).toBe("A single hit.");
});

it("names an unreadable chunk instead of quoting it, and collapses repeated rows", async () => {
  routes({
    "/search": () =>
      Response.json({
        ...SEARCH_BODY,
        results: [
          { paper_id: "paper-1", chunk_id: "c1", text: "   \n\t ", score: 0.9, section: "Appendix", page_start: 12 },
          { paper_id: "paper-1", chunk_id: "c2", text: "\u0000\u0007\ufffd", score: 0.88, section: "Appendix" },
          { paper_id: "paper-1", chunk_id: "c3", text: "Real text.", score: 0.7 },
          { paper_id: "paper-1", chunk_id: "c4", text: "Real  text.", score: 0.69 },
          { paper_id: "paper-2", chunk_id: "c5", text: "Real text.", score: 0.5 },
        ],
      }),
    "/papers/paper-1": () => Response.json({ paper_id: "paper-1", title: "Ragged", authors: [] }),
    "/papers/paper-2": () => Response.json({ paper_id: "paper-2", title: "Elsewhere", authors: [] }),
  });
  await startAsk();

  $("#search-btn").click();
  await vi.waitFor(() => expect(rows().length).toBe(2));

  const ragged = rows()[0];
  // Two blank chunks and two identical ones each collapse to a single row.
  expect(ragged.querySelectorAll(".passage").length).toBe(2);
  const voids = ragged.querySelectorAll<HTMLElement>(".p-void");
  expect(voids.length).toBe(1);
  expect(voids[0].textContent).toContain("unreadable fragment");
  // The fragment keeps the attribution it does have — that is all it can say.
  expect(ragged.querySelector(".p-where")?.textContent).toBe("Appendix · p. 12");
  expect(Array.from(ragged.querySelectorAll<HTMLElement>(".p-quote"), (q) => q.textContent)).toEqual(["Real text."]);
  // The same text in another paper is another paper's evidence, not a repeat.
  expect(rows()[1].querySelector(".p-quote")?.textContent).toBe("Real text.");
  expect($(".rule-label .meta").textContent).toContain("3 passages · 2 papers");
});

it("narrows the search to one picked paper, and lets the chip give it back", async () => {
  const bodies: string[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn((path: string, init?: RequestInit) => {
      if (path === "/search") {
        bodies.push(String(init?.body));
        return Promise.resolve(Response.json({ ...SEARCH_BODY, results: [] }));
      }
      if (path === "/papers?limit=8&query=hops") {
        return Promise.resolve(
          Response.json([{ paper_id: "paper-1", title: "Hops and recall", authors: ["A. Author"], year: 2024 }]),
        );
      }
      return Promise.reject(new Error(`Unexpected request: ${path}`));
    }),
  );
  await startAsk();
  $('#ask-mode-seg button[data-ask-mode="search"]').click();
  expect($("#ask-paper-ctl").hidden).toBe(false);

  const picker = $<HTMLInputElement>("#ask-paper-input");
  picker.value = "hops";
  picker.dispatchEvent(new Event("input"));
  await vi.waitFor(() => expect(document.querySelector("#ask-paper-suggest .sg-title")).not.toBeNull());
  $<HTMLButtonElement>("#ask-paper-suggest button").click();

  // Picking runs the narrowed search straight away, and says which paper.
  await vi.waitFor(() => expect(bodies.length).toBe(1));
  expect(JSON.parse(bodies[0])).toMatchObject({ paper_id: "paper-1", query: "graph retrieval" });
  expect($("#ask-paper-chip").hidden).toBe(false);
  expect($("#ask-paper-chip-label").textContent).toBe("Hops and recall");
  expect(picker.hidden).toBe(true);
  // The empty state owns up to the filter rather than blaming the corpus.
  await vi.waitFor(() => expect($("#ask-result").textContent).toContain("No passages in this paper matched"));

  $<HTMLButtonElement>("#ask-paper-clear").click();
  await vi.waitFor(() => expect(bodies.length).toBe(2));
  expect(JSON.parse(bodies[1]).paper_id).toBeUndefined();
  expect($("#ask-paper-chip").hidden).toBe(true);
  expect(picker.hidden).toBe(false);
});

it("refreshes the library when an arXiv ingestion job completes", async () => {
  const { on } = await import("../frontend/bus.js");
  let libraryChanges = 0;
  on("library-changed", () => libraryChanges++);
  routes({
    "/ingest/source": () => Response.json({ job_id: "ingest-1" }),
    "/jobs/ingest-1": () => Response.json({ status: "completed", papers_processed: 2 }),
  });
  await startAsk();
  $<HTMLInputElement>("#arxiv-query").value = "citation retrieval";

  $("#arxiv-add").click();

  await vi.waitFor(() => expect($("#arxiv-status").textContent).toContain("completed"));
  expect($("#arxiv-status").textContent).toContain("2 processed");
  expect(libraryChanges).toBe(1);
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
  expect(JSON.parse(bodies[1])).toMatchObject({ venue: "NeurIPS", max_hops: 0, mode: "balanced" });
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

it("drops a synthesis stream that lands after a newer Ask has taken over", async () => {
  let releaseStaleStream: (response: Response) => void = () => {
    throw new Error("The first synthesis stream did not start");
  };
  let jobs = 0;
  routes({
    "/synthesize/jobs": () => Response.json({ job_id: `job-${++jobs}` }),
    "/synthesize/jobs/job-1/stream": () =>
      new Promise<Response>((resolve) => {
        releaseStaleStream = resolve;
      }),
    "/synthesize/jobs/job-1/cancel": () => Response.json({ status: "cancelled" }),
    "/synthesize/jobs/job-2/stream": () => new Promise<Response>(() => {}),
    "/search": () => new Promise<Response>(() => {}),
  });
  await startAsk();

  const asked = (path: string) => vi.mocked(fetch).mock.calls.some(([called]) => called === path);
  $("#ask-form").dispatchEvent(new Event("submit", { cancelable: true }));
  await vi.waitFor(() => expect(asked("/synthesize/jobs/job-1/stream")).toBe(true));

  // A Search takeover cancels the Ask — and frees the Ask button — while that
  // first poll is still in flight.
  $("#search-btn").click();
  await vi.waitFor(() => expect($<HTMLButtonElement>("#ask-btn").disabled).toBe(false));

  // The user asks again before the old poll resolves.
  $("#ask-form").dispatchEvent(new Event("submit", { cancelable: true }));
  await vi.waitFor(() => expect(asked("/synthesize/jobs/job-2/stream")).toBe(true));
  expect($<HTMLButtonElement>("#ask-btn").disabled).toBe(true);

  releaseStaleStream(
    new Response(
      'event: job\ndata: {"status":"completed","result":{"answer":"Stale answer.","sources":[],"claims":[]}}\n\n',
    ),
  );
  await new Promise((resolve) => setTimeout(resolve, 0));
  await new Promise((resolve) => setTimeout(resolve, 0));

  // The stale run owns nothing: not the region, not the busy state, not Cancel.
  expect($("#ask-result").textContent).not.toContain("Stale answer.");
  expect($<HTMLButtonElement>("#ask-btn").disabled).toBe(true);
  expect(document.querySelector("#ask-result .btn.ghost")).not.toBeNull();
});

it("reconnects to an active synthesis after refresh and renders its result", async () => {
  let streams = 0;
  routes({
    "/synthesize/jobs": () => Response.json({ job_id: "job-1" }),
    "/synthesize/jobs/job-1/stream": () => {
      streams += 1;
      if (streams === 1) return new Promise<Response>(() => {});
      return new Response(
        'event: job\ndata: {"status":"completed","result":{"answer":"Recovered answer.","sources":[],"claims":[]}}\n\n',
      );
    },
  });
  await startAsk();
  $("#ask-form").dispatchEvent(new Event("submit", { cancelable: true }));
  await vi.waitFor(() => expect(localStorage.getItem("sciquery.ask.active")).toContain("job-1"));

  vi.resetModules();
  document.documentElement.innerHTML = shell;
  const ask = await import("../frontend/ask.js");
  ask.init();

  await vi.waitFor(() => expect($("#ask-result").textContent).toContain("Recovered answer."));
  expect($<HTMLInputElement>("#ask-query").value).toBe("graph retrieval");
  expect(localStorage.getItem("sciquery.ask.active")).toBeNull();
});

it("keeps Search usable while a synthesis runs", async () => {
  routes({
    "/synthesize/jobs": () => Response.json({ job_id: "job-1" }),
    "/synthesize/jobs/job-1/stream": () => new Promise<Response>(() => {}),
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
