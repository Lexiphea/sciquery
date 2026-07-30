import { readFileSync } from "node:fs";
import { beforeEach, describe, expect, it, vi } from "vitest";

// Reading state (the library marker, the ⋮ toggle, resume-at-last-page) and the
// section outline — the two per-paper affordances that hang off the reader.

const shell = readFileSync("src/sciquery/api/static/index.html", "utf8");

vi.mock("pdfjs-dist", () => {
  class GlobalWorkerOptions {
    static workerSrc = "";
  }
  const page = {
    getViewport: ({ scale }: { scale: number }) => ({
      width: 612 * scale,
      height: 792 * scale,
      scale,
      convertToViewportRectangle: (rect: number[]) => rect.map((v) => v * scale),
      convertToViewportPoint: (x: number, y: number) => [x * scale, (792 - y) * scale],
    }),
    render: () => ({ promise: Promise.resolve(), cancel: vi.fn() }),
    streamTextContent: () => ({}),
    getAnnotations: async () => [],
  };
  return {
    GlobalWorkerOptions,
    getDocument: () => ({
      promise: Promise.resolve({ numPages: 6, getPage: async () => page, destroy: async () => {} }),
    }),
    TextLayer: class {
      async render() {}
    },
  };
});

// Same reason as reader.test.ts: node owns a `localStorage` accessor that jsdom
// never gets to replace, so the reader's bare reads would hit undefined.
function memoryStorage(): Storage {
  const entries = new Map<string, string>();
  return {
    get length() {
      return entries.size;
    },
    key: (index: number) => [...entries.keys()][index] ?? null,
    getItem: (key: string) => entries.get(key) ?? null,
    setItem: (key: string, value: string) => {
      entries.set(key, String(value));
    },
    removeItem: (key: string) => {
      entries.delete(key);
    },
    clear: () => {
      entries.clear();
    },
  };
}

interface PaperRow {
  paper_id: string;
  title: string;
  authors: string[];
  year: number;
  reading_status: string;
  last_page: number | null;
}

// One unread paper with no position, one finished paper four pages in.
let papers: PaperRow[];
const CHUNKS = [
  { chunk_id: "c0", section_name: null, page_start: 1, preview: "A Typed PDF" },
  { chunk_id: "c1", section_name: "Introduction", page_start: 1, preview: "Retrieval over…" },
  { chunk_id: "c2", section_name: "Introduction", page_start: 2, preview: "…continues" },
  { chunk_id: "c3", section_name: "  Methods  ", page_start: 3, preview: "We chunk…" },
  { chunk_id: "c4", section_name: "", page_start: 5, preview: "Table 3" },
  { chunk_id: "c5", section_name: "Results", page_start: 6, preview: "Recall rose…" },
];
let chunksStatus = 200;
// Held responses, for the tests that need a request to still be in flight when
// the next gesture lands: the list response carries the state the server had
// when it was built, and a queued PATCH cannot be seen to wait unless the one
// before it is still open.
let holdList = false;
let releaseList: (() => void) | null = null;
let holdPatch = false;
let heldPatches: Array<() => void> = [];

function patches(): Array<[string, Record<string, unknown>]> {
  return vi
    .mocked(fetch)
    .mock.calls.filter(([, init]) => (init as RequestInit | undefined)?.method === "PATCH")
    .map(([input, init]) => [String(input), JSON.parse(String((init as RequestInit).body))]);
}
function patchesFor(paperId: string): Array<Record<string, unknown>> {
  return patches()
    .filter(([path]) => path === "/papers/" + paperId)
    .map(([, body]) => body);
}
function listCalls(): number {
  return vi.mocked(fetch).mock.calls.filter(([input]) => String(input).startsWith("/papers?")).length;
}
function libraryRows(): HTMLElement[] {
  return Array.from(document.querySelectorAll<HTMLElement>("#lib-list .lib-item"));
}
function rowFor(paperId: string): HTMLElement | undefined {
  return libraryRows().find((row) => row.dataset.paperId === paperId);
}
// Open the ⋮ menu on a row and click its read/unread toggle.
function toggleReadFrom(wrap: HTMLElement): void {
  wrap.querySelector<HTMLButtonElement>(".lib-item-menu-button")?.click();
  wrap.querySelector<HTMLButtonElement>(".paper-read-toggle")?.click();
}

beforeEach(() => {
  vi.resetModules();
  chunksStatus = 200;
  holdList = false;
  releaseList = null;
  holdPatch = false;
  heldPatches = [];
  papers = [
    { paper_id: "paper-1", title: "Typed PDF", authors: [], year: 2025, reading_status: "unread", last_page: null },
    { paper_id: "paper-2", title: "Other Paper", authors: [], year: 2024, reading_status: "read", last_page: 4 },
  ];
  document.documentElement.innerHTML = shell;
  vi.stubGlobal("localStorage", memoryStorage());
  window.matchMedia = vi.fn().mockReturnValue({
    matches: false,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  });
  window.requestAnimationFrame = (callback) => window.setTimeout(callback, 0);
  Element.prototype.scrollTo = vi.fn();
  vi.stubGlobal(
    "IntersectionObserver",
    class {
      observe() {}
      unobserve() {}
      disconnect() {}
    },
  );
  vi.stubGlobal(
    "fetch",
    vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
      const path = String(input);
      if (path.startsWith("/papers?")) {
        const wanted = new URL(path, "http://sciquery.test").searchParams.get("reading_status");
        // Built now, not on release: a held response is the state the server had
        // when it answered, which is the whole point of holding it.
        const answer = Response.json(papers.filter((p) => !wanted || p.reading_status === wanted));
        if (!holdList) return Promise.resolve(answer);
        return new Promise((resolve) => {
          releaseList = () => resolve(answer);
        });
      }
      const match = /^\/papers\/([^/?]+)(\/chunks)?/.exec(path);
      const paper = papers.find((p) => p.paper_id === match?.[1]);
      if (match?.[2]) {
        if (chunksStatus !== 200) return Promise.resolve(Response.json({ detail: "Paper not found" }, { status: 404 }));
        return Promise.resolve(Response.json(CHUNKS));
      }
      if (paper && init?.method === "PATCH") {
        const commit = () => {
          Object.assign(paper, JSON.parse(String(init.body)));
          return Response.json(paper);
        };
        if (!holdPatch) return Promise.resolve(commit());
        return new Promise((resolve) => {
          heldPatches.push(() => resolve(commit()));
        });
      }
      if (paper && !init?.method) return Promise.resolve(Response.json(paper));
      if (path.endsWith("/conversations")) return Promise.resolve(Response.json([]));
      if (path.endsWith("/pdf")) return Promise.resolve(new Response(null, { status: 200 }));
      return Promise.resolve(Response.json({}));
    }),
  );
});

async function openReader(): Promise<typeof import("../frontend/read.js")> {
  const read = await import("../frontend/read.js");
  read.init();
  await read.activate();
  await vi.waitFor(() => expect(document.querySelector<HTMLElement>("#zoom-tools")?.hidden).toBe(false));
  return read;
}

describe("reading status in the library", () => {
  it("sends the reading-status filter and names it on the fold", async () => {
    const read = await import("../frontend/read.js");
    read.init();
    const select = document.querySelector<HTMLSelectElement>("#lib-reading");
    if (!select) throw new Error("Missing #lib-reading");
    select.value = "read";
    select.dispatchEvent(new Event("change"));

    await vi.waitFor(() =>
      expect(vi.mocked(fetch).mock.calls.some(([url]) => String(url).includes("reading_status=read"))).toBe(true),
    );
    await vi.waitFor(() => expect(document.querySelectorAll("#lib-list .lib-item")).toHaveLength(1));
    expect(document.querySelector("#lib-filters-active")?.textContent).toBe("read");
    expect(document.querySelector("#lib-list .li-title")?.textContent).toBe("Other Paper");
  });

  it("marks each row with the state the server reported", async () => {
    await openReader();
    const rows = document.querySelectorAll<HTMLElement>("#lib-list .lib-item");
    // paper-1 is opened by activate(), so it has already moved off "unread".
    expect(rows[0].dataset.reading).toBe("reading");
    expect(rows[1].dataset.reading).toBe("read");
    expect(rows[1].querySelector(".li-reading")?.textContent).toBe("Read");
  });

  it("toggles a paper between read and unread from its ⋮ menu", async () => {
    await openReader();
    const row = document.querySelectorAll<HTMLElement>(".lib-item-wrap")[1];
    row.querySelector<HTMLButtonElement>(".lib-item-menu-button")?.click();
    const toggle = row.querySelector<HTMLButtonElement>(".paper-read-toggle");
    expect(toggle?.textContent).toBe("Mark as unread");

    toggle?.click();

    expect(patches()).toContainEqual(["/papers/paper-2", { reading_status: "unread" }]);
    // The row repaints in place — no reload, so a pending delete stays pending.
    expect(row.querySelector<HTMLElement>(".lib-item")?.dataset.reading).toBe("unread");
    expect(toggle?.textContent).toBe("Mark as read");
    expect(document.querySelector("#toast")?.textContent).toBe("Marked as unread.");
  });

  it("keeps a status the reader just changed when a slow list response lands", async () => {
    await openReader();
    holdList = true;
    // A re-sort re-fetches the list. Its response is held open, so it carries the
    // reading state the server had before the next gesture.
    document.querySelector<HTMLButtonElement>(".lib-sort button[data-sort='title']")?.click();
    await vi.waitFor(() => expect(releaseList).not.toBeNull());

    toggleReadFrom(document.querySelectorAll<HTMLElement>(".lib-item-wrap")[1]);
    expect(patchesFor("paper-2")).toEqual([{ reading_status: "unread" }]);
    const stale = rowFor("paper-2");

    releaseList?.();

    // The rows the held response draws are new elements, so the old one leaving
    // the document is the proof this is the re-render and not the list before it.
    await vi.waitFor(() => expect(stale && document.contains(stale)).toBe(false));
    expect(libraryRows()).toHaveLength(2);
    // The stale snapshot still says "read"; the gesture that came after it wins.
    expect(rowFor("paper-2")?.dataset.reading).toBe("unread");
    expect(rowFor("paper-2")?.querySelector(".li-reading")?.textContent).toBe("Unread");
  });

  it("sends two quick reading writes for one paper in the order they were made", async () => {
    await openReader();
    holdPatch = true;
    const wrap = document.querySelectorAll<HTMLElement>(".lib-item-wrap")[1];

    toggleReadFrom(wrap); // read → unread
    toggleReadFrom(wrap); // unread → read again

    // The second write waits on the first rather than racing it, so the record
    // cannot settle on the status the reader already took back.
    expect(patchesFor("paper-2")).toEqual([{ reading_status: "unread" }]);
    heldPatches.shift()?.();

    await vi.waitFor(() => expect(patchesFor("paper-2")).toHaveLength(2));
    expect(patchesFor("paper-2")[1]).toEqual({ reading_status: "read" });
    heldPatches.shift()?.();
    await vi.waitFor(() => expect(papers[1].reading_status).toBe("read"));
  });

  it("drops a row that a status change moved out of the active filter", async () => {
    await openReader();
    const select = document.querySelector<HTMLSelectElement>("#lib-reading");
    if (!select) throw new Error("Missing #lib-reading");
    select.value = "read";
    select.dispatchEvent(new Event("change"));
    await vi.waitFor(() => expect(libraryRows()).toHaveLength(1));
    const before = listCalls();

    toggleReadFrom(document.querySelectorAll<HTMLElement>(".lib-item-wrap")[0]);

    // Nothing marked read is left, so nothing is listed — and the count line says
    // so rather than still claiming a match. No reload was needed to do it.
    expect(libraryRows()).toHaveLength(0);
    expect(document.querySelector("#lib-count")?.textContent).toBe("no matches");
    expect(listCalls()).toBe(before);
  });

  it("names the filters that emptied the list", async () => {
    const { libraryEmptyLine } = await import("../frontend/read.js");
    expect(libraryEmptyLine("", "", "unread")).toBe("No papers are marked unread.");
    expect(libraryEmptyLine("graph", "", "read")).toBe("No papers marked read match “graph”.");
    expect(libraryEmptyLine("graph", "2020–…", "")).toBe("No papers match “graph” in the years 2020–….");
    expect(libraryEmptyLine("", "", "")).toContain("The library is empty.");
  });
});

describe("reading position", () => {
  it("starts an unread paper the moment it is opened", async () => {
    await openReader();

    expect(patches()).toEqual([["/papers/paper-1", { reading_status: "reading" }]]);
    // Starting a paper is not an event worth a toast; only a resume is.
    expect(document.querySelector<HTMLElement>("#toast")?.hidden).toBe(true);
  });

  it("resumes where the reader stopped and offers the way back to page one", async () => {
    localStorage.setItem("sciquery.read.paper", "paper-2");
    await openReader();

    await vi.waitFor(() => expect(document.querySelector(".toast-msg")?.textContent).toBe("Picked up at page 4."));
    expect(document.querySelector("#pdf-scroll")?.scrollTo).toHaveBeenCalled();
    // A finished paper stays finished: opening it is not a status change.
    expect(patches()).toEqual([]);

    document.querySelector<HTMLButtonElement>(".toast-action")?.click();
    expect(patches()).toEqual([["/papers/paper-2", { last_page: 1 }]]);
  });

  it("records the page a debounce after the reader settles, and only when it moved", async () => {
    await openReader();
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    try {
      const scroll = document.querySelector<HTMLElement>("#pdf-scroll");
      if (!scroll) throw new Error("Missing #pdf-scroll");
      // jsdom lays nothing out, so every wrapper sits at offset 0 and
      // currentPage() reads the last of them — a real move away from a null
      // position, and the same value on every scroll after that.
      scroll.dispatchEvent(new Event("scroll"));
      scroll.dispatchEvent(new Event("scroll"));
      await vi.advanceTimersByTimeAsync(1900);
      expect(patches().filter(([, body]) => "last_page" in body)).toEqual([]);

      await vi.advanceTimersByTimeAsync(200);
      expect(patches().filter(([, body]) => "last_page" in body)).toEqual([["/papers/paper-1", { last_page: 6 }]]);

      scroll.dispatchEvent(new Event("scroll"));
      await vi.advanceTimersByTimeAsync(2100);
      expect(patches().filter(([, body]) => "last_page" in body)).toHaveLength(1);
    } finally {
      vi.useRealTimers();
    }
  });

  it("drops the position when the reader leaves before the debounce fires", async () => {
    await openReader();
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    try {
      const scroll = document.querySelector<HTMLElement>("#pdf-scroll");
      if (!scroll) throw new Error("Missing #pdf-scroll");
      scroll.dispatchEvent(new Event("scroll"));

      // Away to another paper inside the window. paper-2 resumes at page 4, which
      // is the proof its PDF is the one on screen when the write comes due.
      document.querySelectorAll<HTMLButtonElement>(".lib-item")[1]?.click();
      await vi.advanceTimersByTimeAsync(500);
      expect(document.querySelector(".toast-msg")?.textContent).toBe("Picked up at page 4.");

      await vi.advanceTimersByTimeAsync(1700);
      // paper-1's page was never written, and paper-2 was certainly not told it
      // is wherever paper-1 was left — that would clobber its own resume point.
      expect(patches().filter(([, body]) => "last_page" in body)).toEqual([]);
    } finally {
      vi.useRealTimers();
    }
  });
});

describe("section outline grouping", () => {
  it("folds consecutive chunks into one entry and keeps the page it opens on", async () => {
    const { outlineSections } = await import("../frontend/read.js");
    expect(outlineSections(CHUNKS)).toEqual([
      { name: "front matter", page: 1, unlabeled: true },
      { name: "Introduction", page: 1, unlabeled: false },
      { name: "Methods", page: 3, unlabeled: false },
      { name: "unlabeled", page: 5, unlabeled: true },
      { name: "Results", page: 6, unlabeled: false },
    ]);
  });

  it("borrows a page from the group when the chunk that opened it had none", async () => {
    const { outlineSections } = await import("../frontend/read.js");
    expect(
      outlineSections([
        { section_name: "Discussion", page_start: null },
        { section_name: "Discussion", page_start: 8 },
        // A section that comes back later is a second landmark, not the same one.
        { section_name: "Methods", page_start: 9 },
        { section_name: "Discussion", page_start: 10 },
      ]),
    ).toEqual([
      { name: "Discussion", page: 8, unlabeled: false },
      { name: "Methods", page: 9, unlabeled: false },
      { name: "Discussion", page: 10, unlabeled: false },
    ]);
    expect(outlineSections(null)).toEqual([]);
    expect(outlineSections([{ chunk_id: "c1" }])).toEqual([{ name: "front matter", page: null, unlabeled: true }]);
  });
});

describe("the outline panel", () => {
  function chunkCalls(): string[] {
    return vi
      .mocked(fetch)
      .mock.calls.map(([input]) => String(input))
      .filter((path) => path.endsWith("/chunks"));
  }

  it("stays shut until asked, then fetches once per paper", async () => {
    await openReader();
    expect(document.querySelector<HTMLElement>("#outline")?.hidden).toBe(true);
    expect(chunkCalls()).toEqual([]);
    expect(document.querySelector<HTMLElement>("#outline-toggle")?.hidden).toBe(false);

    document.querySelector<HTMLButtonElement>("#outline-toggle")?.click();

    await vi.waitFor(() => expect(document.querySelectorAll(".outline-row")).toHaveLength(5));
    expect(chunkCalls()).toEqual(["/papers/paper-1/chunks"]);
    expect(document.querySelector<HTMLElement>("#outline")?.hidden).toBe(false);
    const rows = document.querySelectorAll<HTMLElement>(".outline-row");
    expect(rows[1].querySelector(".ol-name")?.textContent).toBe("Introduction");
    expect(rows[2].querySelector(".ol-page")?.textContent).toBe("3");
    expect(rows[0].dataset.unlabeled).toBe("true");

    // Clicking a section takes the viewer there.
    rows[4].click();
    expect(document.querySelector("#pdf-scroll")?.scrollTo).toHaveBeenCalled();

    // Hidden and shown again: the cache answers, the network is not asked twice.
    document.querySelector<HTMLButtonElement>("#outline-close")?.click();
    expect(document.querySelector<HTMLElement>("#outline")?.hidden).toBe(true);
    document.querySelector<HTMLButtonElement>("#outline-toggle")?.click();
    await vi.waitFor(() => expect(document.querySelectorAll(".outline-row")).toHaveLength(5));
    expect(chunkCalls()).toEqual(["/papers/paper-1/chunks"]);
  });

  it("says so quietly when the outline cannot be loaded", async () => {
    chunksStatus = 404;
    await openReader();
    document.querySelector<HTMLButtonElement>("#outline-toggle")?.click();

    await vi.waitFor(() => expect(document.querySelector("#outline-body .state-quiet")).not.toBeNull());
    expect(document.querySelector("#outline-body")?.textContent).toContain("Could not load the outline");
    expect(document.querySelectorAll(".outline-row")).toHaveLength(0);
  });

  it("follows the focused paper while it is open", async () => {
    await openReader();
    document.querySelector<HTMLButtonElement>("#outline-toggle")?.click();
    await vi.waitFor(() => expect(document.querySelectorAll(".outline-row")).toHaveLength(5));

    document.querySelectorAll<HTMLButtonElement>(".lib-item")[1]?.click();

    await vi.waitFor(() => expect(chunkCalls()).toEqual(["/papers/paper-1/chunks", "/papers/paper-2/chunks"]));
    expect(document.querySelector<HTMLElement>("#outline")?.hidden).toBe(false);
  });
});
