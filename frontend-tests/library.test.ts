import { readFileSync } from "node:fs";
import { beforeEach, describe, expect, it, vi } from "vitest";

const shell = readFileSync("src/sciquery/api/static/index.html", "utf8");
let fetchMock: ReturnType<typeof vi.fn<(input: RequestInfo | URL) => Promise<Response>>>;

function installBrowserShell(): void {
  document.documentElement.innerHTML = shell;
  window.matchMedia = vi.fn().mockReturnValue({
    matches: false,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  });
  window.requestAnimationFrame = (callback) => window.setTimeout(callback, 0);
}

function paperResponse(path: string): Response {
  if (!path.startsWith("/papers?")) return new Response(null, { status: 404 });
  const params = new URL(path, "http://sciquery.test").searchParams;
  const direction = params.get("direction");
  const papers = [
    { paper_id: "p1", title: "Alpha", authors: ["Ada"], year: 2024 },
    { paper_id: "p2", title: "Beta", authors: ["Grace"], year: 2023 },
  ];
  return Response.json(direction === "desc" ? papers.reverse() : papers);
}

// One full page then a short one: the shape that tells the UI where the corpus
// ends without a total from the server.
function pagedResponse(path: string): Response {
  if (!path.startsWith("/papers?")) return new Response(null, { status: 404 });
  const params = new URL(path, "http://sciquery.test").searchParams;
  const offset = Number(params.get("offset") || "0");
  const size = offset ? 3 : 50;
  return Response.json(
    Array.from({ length: size }, (_, i) => ({
      paper_id: "p" + (offset + i),
      title: "Paper " + (offset + i),
      authors: ["Ada"],
      year: 2024,
    })),
  );
}

function rowCount(): number {
  return document.querySelectorAll("#lib-list .lib-item").length;
}

describe("paper library sorting", () => {
  beforeEach(() => {
    vi.resetModules();
    installBrowserShell();
    fetchMock = vi.fn((input: RequestInfo | URL) => Promise.resolve(paperResponse(String(input))));
    vi.stubGlobal("fetch", fetchMock);
  });

  it("selects each sort and reverses it when clicked again", async () => {
    const read = await import("../frontend/read.js");
    read.init();

    const choices: Array<[string, "asc" | "desc"]> = [
      ["title", "asc"],
      ["published", "desc"],
      ["added", "desc"],
    ];
    for (const [sort, firstDirection] of choices) {
      fetchMock.mockClear();
      const button = document.querySelector<HTMLElement>(`[data-sort="${sort}"]`);
      if (!button) throw new Error(`Missing sort button: ${sort}`);
      button.click();
      await vi.waitFor(() => {
        expect(
          fetchMock.mock.calls.some(([url]) => String(url).includes(`sort_by=${sort}&direction=${firstDirection}`)),
        ).toBe(true);
      });
      expect(button.getAttribute("aria-pressed")).toBe("true");

      button.click();
      const reverse = firstDirection === "asc" ? "desc" : "asc";
      await vi.waitFor(() => {
        expect(fetchMock.mock.calls.some(([url]) => String(url).includes(`sort_by=${sort}&direction=${reverse}`))).toBe(
          true,
        );
      });
      expect(button.getAttribute("aria-pressed")).toBe("true");
    }
  });
});

describe("paper library paging", () => {
  beforeEach(() => {
    vi.resetModules();
    installBrowserShell();
    fetchMock = vi.fn((input: RequestInfo | URL) => Promise.resolve(pagedResponse(String(input))));
    vi.stubGlobal("fetch", fetchMock);
  });

  it("appends the next page and keeps the count line honest about the cap", async () => {
    const read = await import("../frontend/read.js");
    read.init();

    // A sort click is the cheapest way to make the library load a first page.
    document.querySelector<HTMLElement>('[data-sort="title"]')?.click();
    await vi.waitFor(() => expect(rowCount()).toBe(50));

    // A full page means the server had more to give, and the line says so
    // rather than letting a round 50 read as a total.
    expect(document.querySelector("#lib-count")?.textContent).toBe("50 papers shown · more to load");
    const more = document.querySelector<HTMLButtonElement>("#lib-list .lib-more");
    expect(more).not.toBeNull();

    more?.click();
    await vi.waitFor(() => expect(rowCount()).toBe(53));
    // Appended, not replaced: the rows already read stay where they were.
    const titles = Array.from(document.querySelectorAll("#lib-list .li-title"), (n) => n.textContent);
    expect(titles[0]).toBe("Paper 0");
    expect(titles[52]).toBe("Paper 52");
    expect(fetchMock.mock.calls.some(([url]) => String(url).includes("offset=50"))).toBe(true);
    // A short page is the end of the corpus: the total is now known and the
    // "show more" affordance retires itself.
    expect(document.querySelector("#lib-count")?.textContent).toBe("53 papers");
    expect(document.querySelector("#lib-list .lib-more")).toBeNull();
  });

  it("sends the year filter and reports a filtered count", async () => {
    const read = await import("../frontend/read.js");
    read.init();
    const yearMin = document.querySelector<HTMLInputElement>("#lib-year-min");
    if (!yearMin) throw new Error("Missing #lib-year-min");
    yearMin.value = "2020";
    yearMin.dispatchEvent(new Event("input"));

    await vi.waitFor(() =>
      expect(fetchMock.mock.calls.some(([url]) => String(url).includes("year_min=2020"))).toBe(true),
    );
    expect(document.querySelector("#lib-filters-active")?.textContent).toBe("2020–…");
    await vi.waitFor(() => expect(rowCount()).toBe(50));
    expect(document.querySelector("#lib-count")?.textContent).toBe("50 papers shown · more to load");
  });
});

describe("re-fetching a paper's metadata", () => {
  beforeEach(() => {
    vi.resetModules();
    installBrowserShell();
  });

  it("posts to /enrich from the ⋮ menu and reports the fields that moved", async () => {
    let releaseEnrich: (response: Response) => void = () => {
      throw new Error("Enrich request did not start");
    };
    fetchMock = vi.fn((input: RequestInfo | URL) => {
      const path = String(input);
      if (path.endsWith("/enrich")) return new Promise<Response>((resolve) => (releaseEnrich = resolve));
      return Promise.resolve(paperResponse(path));
    });
    vi.stubGlobal("fetch", fetchMock);
    const read = await import("../frontend/read.js");
    read.init();
    document.querySelector<HTMLElement>('[data-sort="title"]')?.click();
    await vi.waitFor(() => expect(rowCount()).toBe(2));

    document.querySelector<HTMLButtonElement>(".lib-item-menu-button")?.click();
    const menu = document.querySelector<HTMLElement>(".paper-menu");
    const refetch = menu?.querySelector<HTMLButtonElement>(".paper-refetch");
    if (!menu || !refetch) throw new Error("Missing the re-fetch menu item");
    refetch.click();

    // The wait has a visible home: the item that started it, and a busy line in
    // the menu it started from.
    await vi.waitFor(() => expect(refetch.disabled).toBe(true));
    expect(menu.querySelector(".busy-line")).not.toBeNull();
    expect(fetchMock.mock.calls.some(([url]) => String(url) === "/papers/p1/enrich")).toBe(true);

    releaseEnrich(Response.json({ paper_id: "p1", title: "Alpha", authors: ["Ada"], year: 2024, venue: "NeurIPS" }));
    await vi.waitFor(() => expect(document.querySelector("#toast")?.textContent).toBe("Updated venue."));
  });

  it("toasts the failure and leaves the menu item usable", async () => {
    fetchMock = vi.fn((input: RequestInfo | URL) => {
      const path = String(input);
      if (path.endsWith("/enrich"))
        return Promise.resolve(Response.json({ detail: "No metadata could be fetched" }, { status: 502 }));
      return Promise.resolve(paperResponse(path));
    });
    vi.stubGlobal("fetch", fetchMock);
    const read = await import("../frontend/read.js");
    read.init();
    document.querySelector<HTMLElement>('[data-sort="title"]')?.click();
    await vi.waitFor(() => expect(rowCount()).toBe(2));

    document.querySelector<HTMLButtonElement>(".lib-item-menu-button")?.click();
    const menu = document.querySelector<HTMLElement>(".paper-menu");
    menu?.querySelector<HTMLButtonElement>(".paper-refetch")?.click();

    await vi.waitFor(() =>
      expect(document.querySelector("#toast")?.textContent).toContain("Could not re-fetch metadata"),
    );
    expect(menu?.querySelector<HTMLButtonElement>(".paper-refetch")?.disabled).toBe(false);
    expect(menu?.querySelector(".busy-line")).toBeNull();
  });
});

describe("library count line", () => {
  it("distinguishes a capped page from a complete list", async () => {
    const { libraryCountLine } = await import("../frontend/read.js");
    expect(libraryCountLine(50, false, false)).toBe("50 papers shown · more to load");
    expect(libraryCountLine(228, true, false)).toBe("228 papers");
    expect(libraryCountLine(3, true, true)).toBe("3 papers matching");
    expect(libraryCountLine(1, true, false)).toBe("1 paper");
    expect(libraryCountLine(0, true, true)).toBe("no matches");
    expect(libraryCountLine(0, true, false)).toBe("no papers");
    // Nothing is claimed before the first page lands.
    expect(libraryCountLine(0, false, false)).toBe("");
  });
});

describe("arXiv ID validation", () => {
  it("accepts the shapes an arXiv id is pasted in, and rejects the rest", async () => {
    const { normalizeArxivId } = await import("../frontend/read.js");
    expect(normalizeArxivId("2304.11060")).toBe("2304.11060");
    expect(normalizeArxivId(" 2304.11060v2 ")).toBe("2304.11060v2");
    expect(normalizeArxivId("arXiv:2304.11060")).toBe("2304.11060");
    expect(normalizeArxivId("https://arxiv.org/abs/2304.11060v1")).toBe("2304.11060v1");
    expect(normalizeArxivId("https://arxiv.org/pdf/2304.11060.pdf")).toBe("2304.11060");
    expect(normalizeArxivId("0704.0001")).toBe("0704.0001");
    // Pre-2007 identifiers are still valid arXiv ids.
    expect(normalizeArxivId("cs/0501001")).toBe("cs/0501001");
    expect(normalizeArxivId("cond-mat.str-el/0611256")).toBe("cond-mat.str-el/0611256");

    expect(normalizeArxivId("")).toBeNull();
    expect(normalizeArxivId("2304")).toBeNull();
    expect(normalizeArxivId("230.1106")).toBeNull();
    expect(normalizeArxivId("2304.110")).toBeNull();
    expect(normalizeArxivId("10.1145/3477495.3531937")).toBeNull();
    expect(normalizeArxivId("a paper title")).toBeNull();
  });
});

describe("enrichment diff summary", () => {
  const base = {
    paper_id: "p1",
    title: "Retrieval",
    authors: ["Ada"],
    year: 2024,
    venue: null,
    doi: null,
    arxiv_id: null,
    source: "upload",
  };

  it("names what moved, then counts the rest", async () => {
    const { enrichSummary, changedFields } = await import("../frontend/read.js");
    expect(enrichSummary(base, { ...base })).toBe("No changes found.");
    // Blank and absent are the same value, not a change.
    expect(enrichSummary(base, { ...base, venue: "" })).toBe("No changes found.");
    expect(enrichSummary(base, { ...base, venue: "NeurIPS" })).toBe("Updated venue.");
    expect(enrichSummary(base, { ...base, title: "Graph retrieval", venue: "NeurIPS" })).toBe("Updated title, venue.");
    // Named in field order — the order the dialog lists them in.
    expect(
      enrichSummary(base, {
        ...base,
        title: "Graph retrieval",
        venue: "NeurIPS",
        year: 2023,
        doi: "10.1/x",
        arxiv_id: "2304.11060",
      }),
    ).toBe("Updated title, year, +3 fields.");
    expect(changedFields(base, { ...base, authors: ["Ada", "Grace"] })).toEqual(["authors"]);
    // One extra field past the two named reads as a singular field.
    expect(enrichSummary(base, { ...base, title: "T", venue: "V", year: 1999 })).toBe("Updated title, year, +1 field.");
  });
});
