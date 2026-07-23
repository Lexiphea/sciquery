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
  vi.stubGlobal("d3", {
    line: () => ({ curve: () => vi.fn() }),
    curveCatmullRomClosed: { alpha: () => ({}) },
  });

  await import("../src/sciquery/api/static/js/app.js");
  await vi.waitFor(() => expect(document.querySelector("#view-ask").hidden).toBe(false));

  document.querySelector('[data-view="read"]').click();

  expect(document.querySelector("#view-read").hidden).toBe(false);
  expect(document.querySelector('[data-view="read"]').getAttribute("aria-current")).toBe("page");
  expect(window.location.hash).toBe("#read");
});
