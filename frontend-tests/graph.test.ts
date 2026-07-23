import { readFileSync } from "node:fs";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { init as initGraph } from "../frontend/graph.js";

let init: typeof initGraph;
const shell = readFileSync("src/sciquery/api/static/index.html", "utf8");

function element<T extends Element>(selector: string): T {
  const found = document.querySelector<T>(selector);
  if (!found) throw new Error(`Missing test element: ${selector}`);
  return found;
}

function setup(): void {
  document.documentElement.innerHTML = shell;
}

describe("graph controls", () => {
  beforeEach(async () => {
    vi.resetModules();
    ({ init } = await import("../frontend/graph.js"));
    vi.stubGlobal(
      "fetch",
      vi.fn(() => new Promise<Response>(() => undefined)),
    );
    setup();
  });

  it("resets edge filters, confidence, seed, and requests the static overview URL", () => {
    init();
    element<HTMLElement>("#graph-cites-chip").setAttribute("aria-pressed", "false");
    element<HTMLElement>("#graph-sem-chip").setAttribute("aria-pressed", "false");
    element<HTMLInputElement>("#graph-conf").value = "0.8";
    element<HTMLInputElement>("#graph-seed-input").value = "A seeded paper";

    element<HTMLElement>("#graph-reset").click();

    expect(element("#graph-cites-chip").getAttribute("aria-pressed")).toBe("true");
    expect(element("#graph-sem-chip").getAttribute("aria-pressed")).toBe("true");
    expect(element<HTMLInputElement>("#graph-conf").value).toBe("0");
    expect(element("#graph-conf-val").textContent).toBe("0.00");
    expect(element<HTMLInputElement>("#graph-seed-input").value).toBe("");
    expect(fetch).toHaveBeenCalledWith(
      "/graph/explore?edge_types=both&depth=1&min_confidence=0&limit=150",
      expect.objectContaining({ method: "GET" }),
    );
  });

  it("reports a failed seed search instead of leaving stale suggestions up", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(() => Promise.reject(new TypeError("connection refused"))),
    );
    init();
    const input = element<HTMLInputElement>("#graph-seed-input");
    const box = element<HTMLElement>("#graph-suggest");
    box.innerHTML = "<button>a stale hit</button>";
    box.hidden = false;

    input.value = "attention";
    input.dispatchEvent(new Event("input"));
    await new Promise((resolve) => setTimeout(resolve, 320));

    expect(box.hidden).toBe(false);
    expect(box.querySelectorAll("button")).toHaveLength(0);
    expect(box.textContent).toContain("search unavailable");
  });
});
