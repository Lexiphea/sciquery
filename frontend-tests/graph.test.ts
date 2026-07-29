import { beforeEach, describe, expect, it, vi } from "vitest";
import type { init as initGraph } from "../frontend/graph.js";

let init: typeof initGraph;

const ids = [
  "graph-cites-chip",
  "graph-sem-chip",
  "graph-depth",
  "graph-conf",
  "graph-conf-val",
  "graph-zoom-in",
  "graph-zoom-out",
  "graph-zoom-fit",
  "graph-tray-toggle",
  "graph-tray-list",
  "graph-reset",
  "graph-seed-input",
  "graph-suggest",
  "graph-conf-hist",
  "graph-panel",
  "view-graph",
  "graph-stage",
  "graph-state",
];

function element<T extends Element>(selector: string): T {
  const found = document.querySelector<T>(selector);
  if (!found) throw new Error(`Missing test element: ${selector}`);
  return found;
}

function setup(): void {
  document.body.innerHTML = ids
    .map((id) => {
      if (id === "graph-seed-input" || id === "graph-conf" || id === "graph-depth") return `<input id="${id}">`;
      if (id === "graph-panel" || id === "graph-suggest" || id === "graph-tray-list")
        return `<div id="${id}" hidden></div>`;
      return `<div id="${id}"></div>`;
    })
    .join("");
}

describe("graph controls", () => {
  beforeEach(async () => {
    vi.restoreAllMocks();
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
});
