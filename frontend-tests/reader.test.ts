import { readFileSync } from "node:fs";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

const shell = readFileSync("src/sciquery/api/static/index.html", "utf8");

// Lets a single test make one page's render fail without a second mock module.
const pdf = vi.hoisted(() => ({ failRender: false }));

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
    render: () => ({
      promise: pdf.failRender ? Promise.reject(new Error("bad xref table")) : Promise.resolve(),
      cancel: vi.fn(),
    }),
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
  pdf.failRender = false;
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
  const deleted = new Set<string>();
  vi.stubGlobal(
    "fetch",
    vi.fn((input, init?: RequestInit) => {
      const path = String(input);
      if (path.startsWith("/papers?")) {
        return Promise.resolve(
          Response.json(
            [paper, { paper_id: "paper-2", title: "Other Paper", authors: [], year: 2024 }].filter(
              (p) => !deleted.has(p.paper_id),
            ),
          ),
        );
      }
      if (path === "/papers/paper-1" && init?.method === "PATCH") {
        paper = { ...paper, ...JSON.parse(String(init.body)) };
        return Promise.resolve(Response.json(paper));
      }
      if (init?.method === "DELETE" && /^\/papers\/[^/]+$/.test(path)) {
        deleted.add(path.slice("/papers/".length));
        return Promise.resolve(new Response(null, { status: 204 }));
      }
      if (path.endsWith("/conversations")) return Promise.resolve(Response.json([]));
      if (path.endsWith("/pdf")) return Promise.resolve(new Response(null, { status: 200 }));
      return Promise.resolve(Response.json({}));
    }),
  );
});

afterEach(() => {
  vi.useRealTimers();
});

function deleteCalls(): string[] {
  return vi
    .mocked(fetch)
    .mock.calls.filter(([, init]) => (init as RequestInit | undefined)?.method === "DELETE")
    .map(([input]) => String(input));
}

// The undo window is 6 s of wall clock, so every deferred-delete assertion runs
// on fake timers. They are installed only after the view has settled, because
// activate() drives real promises through the reader.
function clickDelete(row: HTMLElement): void {
  row.querySelector<HTMLButtonElement>(".lib-item-menu-button")?.click();
  row.querySelector<HTMLButtonElement>(".paper-delete")?.click();
}
async function openLibrary(): Promise<void> {
  const read = await import("../frontend/read.js");
  read.init();
  await read.activate();
  await vi.waitFor(() => expect(document.querySelectorAll(".lib-item")).toHaveLength(2));
  await new Promise((resolve) => setTimeout(resolve, 0));
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
}

// Open the reader with an observer that reports every target as visible, so the
// page pipeline actually runs, and a 2d context jsdom is willing to hand out.
async function openReader(): Promise<void> {
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({} as CanvasRenderingContext2D);
  vi.stubGlobal(
    "IntersectionObserver",
    class {
      constructor(private notify: (entries: Array<{ isIntersecting: boolean; target: Element }>) => void) {}
      observe(target: Element) {
        this.notify([{ isIntersecting: true, target }]);
      }
      unobserve() {}
      disconnect() {}
    },
  );
  const read = await import("../frontend/read.js");
  read.init();
  await read.activate();
  await vi.waitFor(() => expect(document.querySelector<HTMLElement>("#zoom-tools")?.hidden).toBe(false));
}

it("resizes both reader sidebars with accessible separator keys", async () => {
  const read = await import("../frontend/read.js");
  read.init();
  const view = document.querySelector<HTMLElement>("#view-read");
  const left = document.querySelector<HTMLElement>('[data-resize="library"]');
  const right = document.querySelector<HTMLElement>('[data-resize="chat"]');
  if (!view || !left || !right) throw new Error("Sidebar resize fixture is incomplete");
  vi.spyOn(window, "getComputedStyle").mockImplementation(((element: Element) => ({
    getPropertyValue: (property: string) => (element === view && property === "--library-width" ? "280px" : "400px"),
  })) as typeof window.getComputedStyle);

  left.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }));
  right.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowLeft", bubbles: true }));

  expect(view.style.getPropertyValue("--library-width")).toBe("290px");
  expect(view.style.getPropertyValue("--chat-width")).toBe("410px");
  expect(left.getAttribute("role")).toBe("separator");
  expect(right.tabIndex).toBe(0);
});

it("refreshes a loaded library when another view adds a paper", async () => {
  const read = await import("../frontend/read.js");
  const { emit } = await import("../frontend/bus.js");
  read.init();
  await read.activate();
  vi.mocked(fetch).mockClear();

  emit("library-changed", "paper-3");

  await vi.waitFor(() =>
    expect(vi.mocked(fetch).mock.calls.filter(([input]) => String(input).startsWith("/papers?"))).toHaveLength(1),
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

// Every field in the PATCH body is recorded as user-protected server-side, so
// a save that echoes the untouched fields back would freeze them against all
// future enrichment.
it("patches only the fields the editor actually changed", async () => {
  const read = await import("../frontend/read.js");

  read.init();
  await read.activate();
  const menuButton = document.querySelector<HTMLButtonElement>(".lib-item-menu-button");
  menuButton?.click();
  document.querySelector<HTMLButtonElement>(".paper-edit")?.click();
  const title = document.querySelector<HTMLInputElement>("#paper-edit-title");
  if (!title) throw new Error("Paper editor fixture is incomplete");
  title.value = "Renamed Paper";
  document
    .querySelector<HTMLFormElement>("#paper-edit-form")
    ?.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));

  await vi.waitFor(() => expect(document.querySelector("#reader-title")?.textContent).toBe("Renamed Paper"));
  const patch = vi.mocked(fetch).mock.calls.find(([, init]) => (init as RequestInit | undefined)?.method === "PATCH");
  if (!patch) throw new Error("No PATCH was issued");
  expect(JSON.parse(String((patch[1] as RequestInit).body))).toEqual({ title: "Renamed Paper" });
});

it("restores the remembered paper when the library opens", async () => {
  localStorage.setItem("sciquery.read.paper", "paper-2");
  const read = await import("../frontend/read.js");

  await read.activate();

  await vi.waitFor(() => expect(document.querySelector("#reader-title")?.textContent).toBe("Other Paper"));
  expect(localStorage.getItem("sciquery.read.paper")).toBe("paper-2");
});

it("commits a deferred delete once the undo window closes", async () => {
  await openLibrary();
  const rows = document.querySelectorAll<HTMLElement>(".lib-item-wrap");

  clickDelete(rows[0]);

  // Removed from the list at once, but nothing has left the corpus yet, and the
  // reader keeps the paper it is showing until the delete is real.
  expect(document.querySelectorAll(".lib-item")).toHaveLength(1);
  expect(deleteCalls()).toEqual([]);
  expect(document.querySelector("#reader-title")?.textContent).toBe("Typed PDF");
  expect(document.querySelector(".toast-action")?.textContent).toBe("Undo");

  await vi.advanceTimersByTimeAsync(6000);
  await vi.advanceTimersByTimeAsync(10);

  expect(deleteCalls()).toEqual(["/papers/paper-1"]);
  expect(document.querySelector("#reader-title")?.textContent).toBe("No paper focused");
  expect(document.querySelectorAll(".lib-item")).toHaveLength(1);
  expect(document.querySelector(".lib-item .li-title")?.textContent).toBe("Other Paper");
});

it("restores the row and skips the request when the delete is undone", async () => {
  await openLibrary();
  const rows = document.querySelectorAll<HTMLElement>(".lib-item-wrap");

  clickDelete(rows[0]);
  expect(document.querySelectorAll(".lib-item")).toHaveLength(1);
  document.querySelector<HTMLButtonElement>(".toast-action")?.click();

  await vi.advanceTimersByTimeAsync(10);
  expect(document.querySelectorAll(".lib-item")).toHaveLength(2);
  expect(document.querySelector(".lib-item .li-title")?.textContent).toBe("Typed PDF");

  // Past the window: an undone delete must never reach the API.
  await vi.advanceTimersByTimeAsync(9000);
  expect(deleteCalls()).toEqual([]);
});

// The server still has the paper for the whole undo window, so anything that
// re-renders the library from it — a search, a year filter, a metadata save —
// would otherwise put the deleted row back and then delete it out from under a
// reader who can still see it listed.
it("keeps a pending delete out of a library reload during the undo window", async () => {
  await openLibrary();
  const rows = document.querySelectorAll<HTMLElement>(".lib-item-wrap");
  const search = document.querySelector<HTMLInputElement>("#lib-search");
  if (!search) throw new Error("Library fixture is incomplete");

  clickDelete(rows[0]);
  expect(document.querySelectorAll(".lib-item")).toHaveLength(1);

  search.value = "paper";
  search.dispatchEvent(new Event("input"));
  await vi.advanceTimersByTimeAsync(400);

  // The reload really happened, and the removed row did not come back with it.
  expect(vi.mocked(fetch).mock.calls.some(([input]) => String(input).includes("query=paper"))).toBe(true);
  expect(document.querySelector("#lib-count")?.textContent).toBe("1 paper matching");
  expect(document.querySelectorAll(".lib-item")).toHaveLength(1);
  expect(document.querySelector(".lib-item .li-title")?.textContent).toBe("Other Paper");

  await vi.advanceTimersByTimeAsync(6000);
  await vi.advanceTimersByTimeAsync(10);
  expect(deleteCalls()).toEqual(["/papers/paper-1"]);
  expect(document.querySelectorAll(".lib-item")).toHaveLength(1);
});

it("flushes a pending delete when a second one starts", async () => {
  await openLibrary();
  const rows = document.querySelectorAll<HTMLElement>(".lib-item-wrap");

  clickDelete(rows[0]);
  clickDelete(rows[1]);

  await vi.advanceTimersByTimeAsync(10);
  expect(deleteCalls()).toEqual(["/papers/paper-1"]);
  expect(document.querySelectorAll(".lib-item")).toHaveLength(0);

  await vi.advanceTimersByTimeAsync(6000);
  await vi.advanceTimersByTimeAsync(10);
  expect(deleteCalls()).toEqual(["/papers/paper-1", "/papers/paper-2"]);
});

it("commits pending deletes with a keepalive request when the page unloads", async () => {
  await openLibrary();
  const rows = document.querySelectorAll<HTMLElement>(".lib-item-wrap");

  clickDelete(rows[0]);
  window.dispatchEvent(new Event("pagehide"));

  await vi.advanceTimersByTimeAsync(10);
  const call = vi.mocked(fetch).mock.calls.find(([, init]) => (init as RequestInit | undefined)?.method === "DELETE");
  if (!call) throw new Error("No DELETE was issued");
  expect(call[0]).toBe("/papers/paper-1");
  expect((call[1] as RequestInit & { keepalive?: boolean }).keepalive).toBe(true);
});

it("stretches the rendered canvas on zoom instead of clearing the page", async () => {
  await openReader();
  const wrapper = document.querySelector<HTMLElement>(".pdf-page");
  if (!wrapper) throw new Error("No page wrapper was built");
  await vi.waitFor(() => expect(wrapper.querySelector("canvas")).not.toBeNull());
  const before = wrapper.querySelector<HTMLCanvasElement>("canvas");
  const width = Number.parseFloat(String(before?.style.width));

  document.querySelector<HTMLButtonElement>("#zoom-in")?.click();

  // Synchronously after the press the same bitmap is still on screen, already at
  // the new size — blurry, not blank — and only then is a sharp one queued.
  expect(wrapper.querySelector("canvas")).toBe(before);
  expect(Number.parseFloat(String(before?.style.width))).toBe(Math.round(width * 1.2));
  expect(Number.parseFloat(wrapper.style.width)).toBe(Math.round(width * 1.2));

  await vi.waitFor(() => expect(wrapper.querySelector("canvas")).not.toBe(before));
  expect(wrapper.querySelectorAll("canvas")).toHaveLength(1);
});

it("offers an inline retry when a page fails to render", async () => {
  pdf.failRender = true;
  await openReader();
  const wrapper = document.querySelector<HTMLElement>(".pdf-page");
  if (!wrapper) throw new Error("No page wrapper was built");

  await vi.waitFor(() => expect(wrapper.querySelector(".page-fail")).not.toBeNull());
  expect(wrapper.querySelector(".page-fail")?.textContent).toContain("page 1 failed to render");
  expect(wrapper.querySelector("canvas")).toBeNull();

  pdf.failRender = false;
  wrapper.querySelector<HTMLButtonElement>(".page-fail .retry")?.click();

  await vi.waitFor(() => expect(wrapper.querySelector("canvas")).not.toBeNull());
  expect(wrapper.querySelector(".page-fail")).toBeNull();
});
