import { readFileSync } from "node:fs";
import { expect, it, vi } from "vitest";

const shell = readFileSync("src/sciquery/api/static/index.html", "utf8");

it("switches views through the browser shell navigation", async () => {
  document.documentElement.innerHTML = shell;
  window.matchMedia = vi.fn().mockReturnValue({
    matches: false,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  });
  window.requestAnimationFrame = (callback) => window.setTimeout(callback, 0);
  window.history.replaceState(null, "", "#ask");
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(Response.json([])));
  await import("../frontend/app.js");
  const askView = document.querySelector<HTMLElement>("#view-ask");
  const readView = document.querySelector<HTMLElement>("#view-read");
  const readButton = document.querySelector<HTMLElement>('[data-view="read"]');
  if (!askView || !readView || !readButton) throw new Error("Shell fixture is incomplete");
  await vi.waitFor(() => expect(askView.hidden).toBe(false));

  readButton.click();

  expect(readView.hidden).toBe(false);
  expect(readButton.getAttribute("aria-current")).toBe("page");
  expect(window.location.hash).toBe("#read");
});

it("keeps user navigation made during the startup preload", async () => {
  vi.resetModules();
  document.documentElement.innerHTML = shell;
  window.matchMedia = vi.fn().mockReturnValue({
    matches: false,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  });
  window.history.replaceState(null, "", "#read");
  let resolvePapers: (response: Response) => void = () => {
    throw new Error("Library preload did not start");
  };
  vi.stubGlobal(
    "fetch",
    vi.fn(
      () =>
        new Promise<Response>((resolve) => {
          resolvePapers = resolve;
        }),
    ),
  );
  await import("../frontend/app.js");
  const askButton = document.querySelector<HTMLElement>('[data-view="ask"]');
  if (!askButton) throw new Error("Shell fixture is incomplete");

  askButton.click();
  resolvePapers(Response.json([{ paper_id: "paper-1", title: "Paper", authors: [] }]));
  await new Promise((resolve) => window.setTimeout(resolve, 20));
  expect(document.querySelector<HTMLElement>("#view-ask")?.hidden).toBe(false);
  expect(window.location.hash).toBe("#ask");
});

it("does not activate a lazy view after navigation moves elsewhere", async () => {
  vi.resetModules();
  document.documentElement.innerHTML = shell;
  window.matchMedia = vi.fn().mockReturnValue({
    matches: false,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  });
  window.requestAnimationFrame = (callback) => window.setTimeout(callback, 0);
  window.history.replaceState(null, "", "#ask");
  const fetchMock = vi.fn().mockResolvedValue(Response.json([]));
  vi.stubGlobal("fetch", fetchMock);
  await import("../frontend/app.js");
  const graphButton = document.querySelector<HTMLElement>('[data-view="graph"]');
  const readButton = document.querySelector<HTMLElement>('[data-view="read"]');
  if (!graphButton || !readButton) throw new Error("Shell fixture is incomplete");

  graphButton.click();
  readButton.click();
  await new Promise((resolve) => window.setTimeout(resolve, 20));

  expect(fetchMock.mock.calls.some(([input]) => String(input).startsWith("/graph/explore"))).toBe(false);
});
