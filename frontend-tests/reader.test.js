import { readFileSync } from "node:fs";
import { beforeEach, expect, it, vi } from "vitest";

const shell = readFileSync("src/sciquery/api/static/index.html", "utf8");

vi.mock("/static/vendor/pdfjs/pdf.min.mjs", () => {
  class GlobalWorkerOptions {
    static workerSrc = "";
  }
  const page = {
    getViewport: ({ scale }) => ({ width: 612 * scale, height: 792 * scale, scale }),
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
  const read = await import("../src/sciquery/api/static/js/read.js");

  await read.activate();

  await vi.waitFor(() => expect(document.querySelector("#zoom-tools").hidden).toBe(false));
  expect(document.querySelector("#reader-state").textContent).not.toContain("PDF engine failed");
});
