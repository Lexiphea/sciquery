import { readFileSync } from "node:fs";
import { beforeEach, describe, expect, it, vi } from "vitest";

const shell = readFileSync("src/sciquery/api/static/index.html", "utf8");

function installBrowserShell() {
  document.documentElement.innerHTML = shell;
  window.matchMedia = vi.fn().mockReturnValue({
    matches: false,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  });
  window.requestAnimationFrame = (callback) => window.setTimeout(callback, 0);
}

function paperResponse(path) {
  if (!path.startsWith("/papers?")) return new Response(null, { status: 404 });
  const params = new URL(path, "http://sciquery.test").searchParams;
  const direction = params.get("direction");
  const papers = [
    { paper_id: "p1", title: "Alpha", authors: ["Ada"], year: 2024 },
    { paper_id: "p2", title: "Beta", authors: ["Grace"], year: 2023 },
  ];
  return Response.json(direction === "desc" ? papers.reverse() : papers);
}

describe("paper library sorting", () => {
  beforeEach(() => {
    installBrowserShell();
    vi.stubGlobal("fetch", vi.fn((path) => Promise.resolve(paperResponse(String(path)))));
  });

  it("selects each sort and reverses it when clicked again", async () => {
    const read = await import("../src/sciquery/api/static/js/read.js");
    read.init();

    for (const [sort, firstDirection] of [
      ["title", "asc"],
      ["published", "desc"],
      ["added", "desc"],
    ]) {
      const button = document.querySelector(`[data-sort="${sort}"]`);
      button.click();
      await vi.waitFor(() => {
        expect(fetch.mock.calls.some(([url]) =>
          String(url).includes(`sort_by=${sort}&direction=${firstDirection}`)
        )).toBe(true);
      });
      expect(button.getAttribute("aria-pressed")).toBe("true");

      button.click();
      const reverse = firstDirection === "asc" ? "desc" : "asc";
      await vi.waitFor(() => {
        expect(fetch.mock.calls.some(([url]) =>
          String(url).includes(`sort_by=${sort}&direction=${reverse}`)
        )).toBe(true);
      });
    }
  });
});
