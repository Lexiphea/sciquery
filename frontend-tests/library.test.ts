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

describe("paper library sorting", () => {
  beforeEach(() => {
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
