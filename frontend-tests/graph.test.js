import { beforeEach, describe, expect, it, vi } from "vitest";

let init;

const ids = [
  "graph-cites-chip", "graph-sem-chip", "graph-depth", "graph-conf",
  "graph-conf-val", "graph-zoom-in", "graph-zoom-out", "graph-zoom-fit",
  "graph-tray-toggle", "graph-tray-list", "graph-reset", "graph-seed-input",
  "graph-suggest", "graph-conf-hist", "graph-panel", "view-graph",
  "graph-stage", "graph-state",
];

function setup() {
  document.body.innerHTML = ids.map((id) => {
    if (id === "graph-seed-input" || id === "graph-conf" || id === "graph-depth") return `<input id="${id}">`;
    if (id === "graph-panel" || id === "graph-suggest" || id === "graph-tray-list") return `<div id="${id}" hidden></div>`;
    return `<div id="${id}"></div>`;
  }).join("");
}

describe("graph controls", () => {
  beforeEach(async () => {
    vi.restoreAllMocks();
    vi.resetModules();
    const line = vi.fn(() => ({ curve: vi.fn(() => vi.fn()) }));
    vi.stubGlobal("d3", {
      line,
      curveCatmullRomClosed: { alpha: vi.fn(() => ({})) },
    });
    ({ init } = await import("../src/sciquery/api/static/js/graph.js"));
    vi.stubGlobal("fetch", vi.fn(() => new Promise(() => {})));
    setup();
  });

  it("resets edge filters, confidence, seed, and requests the static overview URL", () => {
    init();
    document.querySelector("#graph-cites-chip").setAttribute("aria-pressed", "false");
    document.querySelector("#graph-sem-chip").setAttribute("aria-pressed", "false");
    document.querySelector("#graph-conf").value = "0.8";
    document.querySelector("#graph-seed-input").value = "A seeded paper";

    document.querySelector("#graph-reset").click();

    expect(document.querySelector("#graph-cites-chip").getAttribute("aria-pressed")).toBe("true");
    expect(document.querySelector("#graph-sem-chip").getAttribute("aria-pressed")).toBe("true");
    expect(document.querySelector("#graph-conf").value).toBe("0");
    expect(document.querySelector("#graph-conf-val").textContent).toBe("0.00");
    expect(document.querySelector("#graph-seed-input").value).toBe("");
    expect(fetch).toHaveBeenCalledWith(
      "/graph/explore?edge_types=both&depth=1&min_confidence=0&limit=150",
      expect.objectContaining({ method: "GET" }),
    );
  });
});
