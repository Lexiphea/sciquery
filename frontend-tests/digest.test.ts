import { readFileSync } from "node:fs";
import { beforeEach, expect, it, vi } from "vitest";

const shell = readFileSync("src/sciquery/api/static/index.html", "utf8");

let fetchMock: ReturnType<typeof vi.fn>;

beforeEach(() => {
  vi.resetModules();
  document.documentElement.innerHTML = shell;
});

function $<T extends HTMLElement = HTMLElement>(selector: string): T {
  const node = document.querySelector<T>(selector);
  if (!node) throw new Error(`Digest fixture is missing ${selector}`);
  return node;
}
function all(selector: string): HTMLElement[] {
  return Array.from(document.querySelectorAll<HTMLElement>(selector));
}
function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}
/** Route by "METHOD path"; anything unrouted rejects, so a stray call is a failure. */
function routes(table: Record<string, () => Response>): void {
  fetchMock = vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
    const key = (init?.method || "GET") + " " + String(input);
    const route = table[key];
    if (!route) return Promise.reject(new Error(`Unexpected request: ${key}`));
    return Promise.resolve(route());
  });
  vi.stubGlobal("fetch", fetchMock);
}
const flush = () => new Promise((resolve) => setTimeout(resolve, 0));

const PENDING_PATH = "GET /digest?status=pending&limit=50";

const ITEMS = [
  {
    id: "d1",
    arxiv_id: "2401.00003",
    title: "Graph Citation Retrieval",
    authors: ["Ada Lovelace", "Grace Hopper"],
    year: 2026,
    abstract: "Citation graph retrieval, revisited.",
    categories: ["cs.IR"],
    score: 0.812,
    status: "pending",
  },
  {
    id: "d2",
    arxiv_id: "2401.00004",
    title: "Climate Downscaling",
    authors: ["Marie Curie"],
    year: 2026,
    abstract: null,
    categories: ["physics.ao-ph"],
    score: null,
    status: "pending",
  },
];

function queue(items: unknown[] = ITEMS) {
  return { items, counts: { pending: items.length, accepted: 0, dismissed: 0 } };
}

async function openDigest() {
  const digest = await import("../frontend/digest.js");
  digest.init();
  $("#digest-open").click();
  await flush();
  return digest;
}

it("renders pending candidates with their meta, score meter and folded abstract", async () => {
  routes({ [PENDING_PATH]: () => json(queue()) });
  await openDigest();

  const rows = all(".dg-row");
  expect(rows.length).toBe(2);
  expect($(".dg-row .dg-title").textContent).toBe("Graph Citation Retrieval");
  expect($(".dg-row .dg-title").getAttribute("href")).toBe("https://arxiv.org/abs/2401.00003");
  expect($(".dg-row .dg-sub").textContent).toBe("Ada Lovelace, Grace Hopper · 2026");
  expect($(".dg-row .dg-val").textContent).toBe("0.812");
  expect($<HTMLElement>(".dg-row .dg-fill").style.width).toBe("81.2%");
  // The abstract is present but folded, and only where there is one.
  const fold = $<HTMLDetailsElement>(".dg-row .dg-abstract");
  expect(fold.open).toBe(false);
  expect(fold.querySelector("p")?.textContent).toBe("Citation graph retrieval, revisited.");
  expect(rows[1].querySelector(".dg-abstract")).toBeNull();
  // An unscored candidate says so rather than drawing an empty bar.
  expect(rows[1].querySelector(".dg-meter")?.classList.contains("unscored")).toBe(true);
  // The library affordance carries the pending count.
  expect($("#digest-badge").hidden).toBe(false);
  expect($("#digest-badge").textContent).toBe("2");
});

it("shows an honest empty state when nothing is pending", async () => {
  routes({ [PENDING_PATH]: () => json(queue([])) });
  await openDigest();

  expect($(".dg-empty .big").textContent).toBe("Nothing pending");
  expect($(".dg-empty p").textContent).toContain("Fetch to check arXiv");
  expect(all(".dg-row").length).toBe(0);
  expect($("#digest-badge").hidden).toBe(true);
});

it("accepting a candidate keeps the row and marks it added to the library", async () => {
  routes({
    [PENDING_PATH]: () => json(queue()),
    "POST /digest/d1/accept": () => json({ ...ITEMS[0], status: "accepted", paper_id: "p9" }),
  });
  const { on } = await import("../frontend/bus.js");
  let libraryChanges = 0;
  on("library-changed", () => libraryChanges++);
  await openDigest();

  const accept = $<HTMLButtonElement>('.dg-row[data-id="d1"] .dg-accept');
  accept.click();
  expect(accept.classList.contains("busy")).toBe(true);
  expect(accept.textContent).toContain("Downloading");
  expect(accept.disabled).toBe(true);
  expect($<HTMLButtonElement>('.dg-row[data-id="d1"] .dg-dismiss').disabled).toBe(true);
  await flush();

  const row = $('.dg-row[data-id="d1"]');
  expect(row.classList.contains("accepted")).toBe(true);
  expect(row.querySelector(".dg-added > span")?.textContent).toBe("added to library");
  expect(row.querySelector(".dg-actions")).toBeNull();
  expect($("#digest-status").textContent).toContain("Added to your library");
  expect(libraryChanges).toBe(1);
  // The row stays; only the review count drops.
  expect(all(".dg-row").length).toBe(2);
  expect($("#digest-badge").textContent).toBe("1");
});

it("an accepted row jumps into the reader and gets out of the way", async () => {
  routes({
    [PENDING_PATH]: () => json(queue()),
    "POST /digest/d1/accept": () => json({ ...ITEMS[0], status: "accepted", paper_id: "p9" }),
  });
  const { on } = await import("../frontend/bus.js");
  const { scrim } = await import("../frontend/dom.js");
  const opened: string[] = [];
  on("open-reader", (paperId) => opened.push(paperId));
  await openDigest();

  $<HTMLButtonElement>('.dg-row[data-id="d1"] .dg-accept').click();
  await flush();

  const open = $<HTMLButtonElement>('.dg-row[data-id="d1"] .dg-open');
  expect(open.textContent).toBe("open in reader");
  open.click();
  expect(opened).toEqual(["p9"]);
  // The panel sits on the shared scrim, so it has to step aside for the reader.
  expect(scrim.depth).toBe(0);
  expect($("#digest-open").getAttribute("aria-expanded")).toBe("false");
});

it("a queue read back with a decided item offers the same way in", async () => {
  const already = { ...ITEMS[0], id: "d3", status: "accepted", paper_id: "p7" };
  routes({ [PENDING_PATH]: () => json(queue([already, ITEMS[1]])) });
  const { on } = await import("../frontend/bus.js");
  const opened: string[] = [];
  on("open-reader", (paperId) => opened.push(paperId));
  await openDigest();

  const row = $('.dg-row[data-id="d3"]');
  expect(row.classList.contains("accepted")).toBe(true);
  expect(row.querySelector(".dg-actions")).toBeNull();
  $<HTMLButtonElement>('.dg-row[data-id="d3"] .dg-open').click();
  expect(opened).toEqual(["p7"]);
  // A pending row is untouched by any of this.
  expect(document.querySelector('.dg-row[data-id="d2"] .dg-accept')).not.toBeNull();
});

it("an accepted row without a paper id stays a note and nothing more", async () => {
  routes({
    [PENDING_PATH]: () => json(queue()),
    "POST /digest/d1/accept": () => json({ ...ITEMS[0], status: "accepted", paper_id: null }),
  });
  await openDigest();

  $<HTMLButtonElement>('.dg-row[data-id="d1"] .dg-accept').click();
  await flush();

  expect($('.dg-row[data-id="d1"] .dg-added')).not.toBeNull();
  expect(document.querySelector('.dg-row[data-id="d1"] .dg-open')).toBeNull();
});

it("dismissing a candidate removes its row and leaves the rest reviewable", async () => {
  routes({
    [PENDING_PATH]: () => json(queue()),
    "POST /digest/d1/dismiss": () => json({ ...ITEMS[0], status: "dismissed" }),
  });
  await openDigest();

  $<HTMLButtonElement>('.dg-row[data-id="d1"] .dg-dismiss').click();
  await flush();

  expect(document.querySelector('.dg-row[data-id="d1"]')).toBeNull();
  expect(all(".dg-row").length).toBe(1);
  expect($("#digest-badge").textContent).toBe("1");
});

it("dismissing the last candidate falls back to the empty state", async () => {
  routes({
    [PENDING_PATH]: () => json(queue([ITEMS[0]])),
    "POST /digest/d1/dismiss": () => json({ ...ITEMS[0], status: "dismissed" }),
  });
  await openDigest();

  $<HTMLButtonElement>(".dg-dismiss").click();
  await flush();
  expect($(".dg-empty .big").textContent).toBe("Nothing pending");
});

it("a failed verdict restores the buttons and reports why", async () => {
  routes({
    [PENDING_PATH]: () => json(queue()),
    "POST /digest/d1/accept": () => json({ detail: "arXiv is unreachable" }, 502),
  });
  await openDigest();

  const accept = $<HTMLButtonElement>('.dg-row[data-id="d1"] .dg-accept');
  accept.click();
  await flush();

  expect(accept.disabled).toBe(false);
  expect(accept.classList.contains("busy")).toBe(false);
  expect(accept.textContent).toBe("Accept");
  expect($("#digest-status").textContent).toBe("arXiv is unreachable");
  expect($("#digest-status").className).toContain("error");
});

it("Fetch now shows the busy state, reports the skips, and reloads the queue", async () => {
  let listed = 0;
  routes({
    [PENDING_PATH]: () => {
      listed += 1;
      return json(queue(listed === 1 ? [] : ITEMS));
    },
    "POST /digest/fetch": () =>
      json({ categories: ["cs.IR", "cs.CL"], fetched: 50, added: 2, skipped_in_corpus: 12, skipped_seen: 36 }),
  });
  await openDigest();
  expect(all(".dg-row").length).toBe(0);

  const button = $<HTMLButtonElement>("#digest-fetch");
  button.click();
  expect(button.disabled).toBe(true);
  expect(button.classList.contains("busy")).toBe(true);
  expect(button.textContent).toBe("Checking arXiv…");
  await flush();
  await flush();

  expect(button.disabled).toBe(false);
  expect(button.classList.contains("busy")).toBe(false);
  expect(button.textContent).toBe("Fetch now");
  expect($("#digest-status").textContent).toBe("2 new candidates · 12 already in your library · 36 already reviewed");
  expect($("#digest-scope").textContent).toBe("cs.IR · cs.CL");
  expect(all(".dg-row").length).toBe(2);
});

it("a fetch with no corpus categories says so instead of claiming a result", async () => {
  routes({
    [PENDING_PATH]: () => json(queue([])),
    "POST /digest/fetch": () => json({ categories: [], fetched: 0, added: 0, skipped_in_corpus: 0, skipped_seen: 0 }),
  });
  await openDigest();
  $("#digest-fetch").click();
  await flush();
  await flush();

  expect($("#digest-status").textContent).toContain("No arXiv categories in the corpus yet");
});

it("the panel takes the shared scrim and gives it back on close", async () => {
  routes({ [PENDING_PATH]: () => json(queue()) });
  const { scrim } = await import("../frontend/dom.js");
  const digest = await openDigest();

  expect($("#digest-panel").hidden).toBe(false);
  expect($("#digest-open").getAttribute("aria-expanded")).toBe("true");
  expect(scrim.depth).toBe(1);

  expect(digest.closePanel()).toBe(true);
  expect(scrim.depth).toBe(0);
  expect($("#digest-open").getAttribute("aria-expanded")).toBe("false");
  // A second close is not a second scrim pop.
  expect(digest.closePanel()).toBe(false);
  expect(scrim.depth).toBe(0);
});

it("reports a failed load instead of showing an empty queue", async () => {
  routes({ [PENDING_PATH]: () => json({ detail: "database is locked" }, 500) });
  await openDigest();

  expect($(".error-state").textContent).toContain("Could not load the digest.");
  expect(document.querySelector(".dg-empty")).toBeNull();
});
