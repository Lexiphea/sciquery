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
