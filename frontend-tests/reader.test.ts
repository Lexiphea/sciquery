import { readFileSync } from "node:fs";
import { beforeEach, expect, it, vi } from "vitest";

const shell = readFileSync("src/sciquery/api/static/index.html", "utf8");

vi.mock("pdfjs-dist", () => {
  class GlobalWorkerOptions {
    static workerSrc = "";
  }
  const page = {
    getViewport: ({ scale }: { scale: number }) => ({ width: 612 * scale, height: 792 * scale, scale }),
    render: () => ({ promise: Promise.resolve(), cancel: vi.fn() }),
    streamTextContent: () => ({}),
  };
  return {
    GlobalWorkerOptions,
    getDocument: () => ({
      promise: Promise.resolve({ numPages: 1, getPage: async () => page, destroy: async () => {} }),
    }),
    TextLayer: class { async render() {} },
  };
});

beforeEach(() => {
  vi.resetModules();
  document.documentElement.innerHTML = shell;
  localStorage.clear();
  window.matchMedia = vi.fn().mockReturnValue({
    matches: false,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  });
  vi.stubGlobal("IntersectionObserver", class {
    observe() {}
    disconnect() {}
  });
  vi.stubGlobal("fetch", vi.fn((input) => {
    const path = String(input);
    if (path.startsWith("/papers?")) {
      return Promise.resolve(Response.json([
        { paper_id: "paper-1", title: "Typed PDF", authors: [], year: 2025 },
      ]));
    }
    if (path.endsWith("/conversations")) return Promise.resolve(Response.json([]));
    if (path.endsWith("/pdf")) return Promise.resolve(new Response(null, { status: 200 }));
    return Promise.resolve(Response.json({}));
  }));
});

it("opens a PDF.js module whose GlobalWorkerOptions export is class-shaped", async () => {
  const read = await import("../frontend/read.js");

  await read.activate();

  const zoomTools = document.querySelector<HTMLElement>("#zoom-tools");
  const readerState = document.querySelector<HTMLElement>("#reader-state");
  if (!zoomTools || !readerState) throw new Error("Reader fixture is incomplete");
  await vi.waitFor(() => expect(zoomTools.hidden).toBe(false));
  expect(readerState.textContent).not.toContain("PDF engine failed");
});
