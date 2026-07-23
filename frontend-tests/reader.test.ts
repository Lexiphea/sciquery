import { readFileSync } from "node:fs";
import { beforeEach, expect, it, vi } from "vitest";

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
      promise: Promise.resolve({ numPages: 1, getPage: async () => page, destroy: async () => {} }),
    }),
    TextLayer: class {
      async render() {}
    },
  };
});

// Node owns a `localStorage` accessor on globalThis that stays undefined unless
// --localstorage-file is passed, and vitest's jsdom environment skips copying
// any window key that the node global already defines — so jsdom's Storage
// never lands and the reader's bare `localStorage` reads hit undefined.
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

beforeEach(() => {
  vi.resetModules();
  document.documentElement.innerHTML = shell;
  vi.stubGlobal("localStorage", memoryStorage());
  window.matchMedia = vi.fn().mockReturnValue({
    matches: false,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  });
  vi.stubGlobal(
    "IntersectionObserver",
    class {
      observe() {}
      disconnect() {}
    },
  );
  let paper = {
    paper_id: "paper-1",
    title: "Typed PDF",
    authors: [] as string[],
    year: 2025,
    venue: null as string | null,
    doi: null as string | null,
  };
  let deleted = false;
  vi.stubGlobal(
    "fetch",
    vi.fn((input, init?: RequestInit) => {
      const path = String(input);
      if (path.startsWith("/papers?")) {
        return Promise.resolve(
          Response.json([
            ...(deleted ? [] : [paper]),
            { paper_id: "paper-2", title: "Other Paper", authors: [], year: 2024 },
          ]),
        );
      }
      if (path === "/papers/paper-1" && init?.method === "PATCH") {
        paper = { ...paper, ...JSON.parse(String(init.body)) };
        return Promise.resolve(Response.json(paper));
      }
      if (path === "/papers/paper-1" && init?.method === "DELETE") {
        deleted = true;
        return Promise.resolve(new Response(null, { status: 204 }));
      }
      if (path.endsWith("/conversations")) return Promise.resolve(Response.json([]));
      if (path.endsWith("/pdf")) return Promise.resolve(new Response(null, { status: 200 }));
      return Promise.resolve(Response.json({}));
    }),
  );
});

it("coalesces the startup library preload", async () => {
  const read = await import("../frontend/read.js");

  const first = read.preloadLibrary();
  const second = read.preloadLibrary();

  await Promise.all([first, second]);
  const calls = vi.mocked(fetch).mock.calls.filter(([input]) => String(input).startsWith("/papers?"));
  expect(calls).toHaveLength(1);
});

it("renders the PDF once the document opens", async () => {
  const read = await import("../frontend/read.js");

  await read.activate();

  const zoomTools = document.querySelector<HTMLElement>("#zoom-tools");
  const readerState = document.querySelector<HTMLElement>("#reader-state");
  const pageIndicator = document.querySelector<HTMLElement>("#page-ind");
  if (!zoomTools || !readerState || !pageIndicator) throw new Error("Reader fixture is incomplete");
  await vi.waitFor(() => expect(zoomTools.hidden).toBe(false));
  expect(readerState.textContent).toBe("");
  expect(pageIndicator.textContent).toBe("p. 1 / 1");
});

it("opens and dismisses a library-row options menu with focus restored", async () => {
  const read = await import("../frontend/read.js");

  read.init();
  await read.activate();
  const menuButton = document.querySelector<HTMLButtonElement>(".lib-item-menu-button");
  const menu = document.querySelector<HTMLElement>(".paper-menu");
  const edit = menu?.querySelector<HTMLButtonElement>("button");
  if (!menuButton || !menu || !edit) throw new Error("Paper menu fixture is incomplete");

  menuButton.click();
  expect(menu.hidden).toBe(false);
  expect(document.activeElement).toBe(edit);
  edit.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
  expect(menu.hidden).toBe(true);
  expect(document.activeElement).toBe(menuButton);
});

it("edits paper metadata from its library-row options menu", async () => {
  const read = await import("../frontend/read.js");

  read.init();
  await read.activate();
  const menuButton = document.querySelector<HTMLButtonElement>(".lib-item-menu-button");
  const menu = document.querySelector<HTMLElement>(".paper-menu");
  const edit = menu?.querySelector<HTMLButtonElement>("button");
  if (!menuButton || !menu || !edit) throw new Error("Paper menu fixture is incomplete");
  menuButton.click();
  edit.click();
  expect(document.querySelector("#paper-edit-dialog")?.hasAttribute("open")).toBe(true);
  const title = document.querySelector<HTMLInputElement>("#paper-edit-title");
  const authors = document.querySelector<HTMLInputElement>("#paper-edit-authors");
  const year = document.querySelector<HTMLInputElement>("#paper-edit-year");
  const venue = document.querySelector<HTMLInputElement>("#paper-edit-venue");
  const doi = document.querySelector<HTMLInputElement>("#paper-edit-doi");
  if (!title || !authors || !year || !venue || !doi) throw new Error("Paper editor fixture is incomplete");
  title.value = "Renamed Paper";
  authors.value = "Ada Lovelace, Grace Hopper";
  year.value = "2026";
  venue.value = "Journal of Useful Tests";
  doi.value = "10.1000/example";
  document
    .querySelector<HTMLFormElement>("#paper-edit-form")
    ?.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));

  await vi.waitFor(() => expect(document.querySelector("#reader-title")?.textContent).toBe("Renamed Paper"));
  expect(document.querySelector(".lib-item .li-title")?.textContent).toBe("Renamed Paper");
  expect(document.querySelector(".lib-item .li-sub")?.textContent).toContain("Ada Lovelace");
  expect(document.querySelector(".lib-item .li-sub")?.textContent).toContain("2026");
});

it("restores the remembered paper when the library opens", async () => {
  localStorage.setItem("sciquery.read.paper", "paper-2");
  const read = await import("../frontend/read.js");

  await read.activate();

  await vi.waitFor(() => expect(document.querySelector("#reader-title")?.textContent).toBe("Other Paper"));
  expect(localStorage.getItem("sciquery.read.paper")).toBe("paper-2");
});

it("deletes a paper from its library-row options menu", async () => {
  vi.spyOn(window, "confirm").mockReturnValue(true);
  const read = await import("../frontend/read.js");

  read.init();
  await read.activate();
  const firstRow = document.querySelector<HTMLElement>(".lib-item-wrap");
  firstRow?.querySelector<HTMLButtonElement>(".lib-item-menu-button")?.click();
  firstRow?.querySelector<HTMLButtonElement>(".paper-delete")?.click();

  // The first count pins optimistic removal; the post-wait count pins that refetch does not re-add it.
  expect(document.querySelectorAll(".lib-item")).toHaveLength(1);
  await vi.waitFor(() => expect(document.querySelector("#reader-title")?.textContent).toBe("No paper focused"));
  expect(document.querySelectorAll(".lib-item")).toHaveLength(1);
  expect(document.querySelector(".lib-item .li-title")?.textContent).toBe("Other Paper");
});
