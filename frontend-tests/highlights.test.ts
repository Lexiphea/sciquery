import { readFileSync } from "node:fs";
import { beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import type { Highlight, Note } from "../frontend/highlights.js";

// Highlights (F13): anchoring by text quote, painting the marks a page's text
// layer can still account for, and the pane that lists the rest.

const shell = readFileSync("src/sciquery/api/static/index.html", "utf8");

type Module = typeof import("../frontend/highlights.js");

let highlights: Module;
let stored: Highlight[];
let storedNotes: Note[];
let jumps: number[];
let refits: number;
let nextId: number;
let paperCounter = 0;
// Which paper the pages in #pdf-pages belong to, as the reader would report it.
let viewer: string | null;

// The module owns document-level listeners, so it is initialised once for the
// file; each test works on a fresh paper id instead of a fresh module.
beforeAll(async () => {
  document.documentElement.innerHTML = shell;
  window.requestAnimationFrame = (callback) => window.setTimeout(callback, 0);
  highlights = await import("../frontend/highlights.js");
  highlights.initHighlights({
    jumpToPage: (page) => jumps.push(page),
    refit: () => {
      refits += 1;
    },
    viewerPaper: () => viewer,
  });
});

beforeEach(() => {
  stored = [];
  storedNotes = [];
  jumps = [];
  refits = 0;
  nextId = 0;
  viewer = null;
  document.querySelector("#pdf-pages")?.replaceChildren();
  vi.stubGlobal(
    "fetch",
    vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
      const path = String(input);
      const notes = /^\/papers\/([^/]+)\/notes(?:\/(.+))?$/.exec(path);
      if (notes) return Promise.resolve(noteResponse(notes[1], notes[2], init));
      const match = /^\/papers\/([^/]+)\/highlights(?:\/(.+))?$/.exec(path);
      if (!match) return Promise.resolve(Response.json({}));
      if (init?.method === "POST") {
        const body = JSON.parse(String(init.body)) as Omit<Highlight, "id">;
        const created = { ...body, id: "h" + ++nextId };
        stored.push(created);
        return Promise.resolve(Response.json({ ...created, paper_id: match[1] }, { status: 201 }));
      }
      if (init?.method === "PATCH") {
        const body = JSON.parse(String(init.body)) as { tag: Highlight["tag"] };
        stored = stored.map((item) => (item.id === match[2] ? { ...item, tag: body.tag } : item));
        const patched = stored.find((item) => item.id === match[2]);
        return Promise.resolve(Response.json({ ...patched, paper_id: match[1] }));
      }
      if (init?.method === "DELETE") {
        stored = stored.filter((item) => item.id !== match[2]);
        return Promise.resolve(Response.json({ status: "deleted" }));
      }
      return Promise.resolve(Response.json(stored.map((item) => ({ ...item, paper_id: match[1] }))));
    }),
  );
});

function noteResponse(paper: string, id: string | undefined, init?: RequestInit): Response {
  const body = init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : {};
  if (init?.method === "POST") {
    const created: Note = {
      id: "n" + ++nextId,
      highlight_id: typeof body.highlight_id === "string" ? body.highlight_id : null,
      text: String(body.text),
    };
    storedNotes.push(created);
    return Response.json({ ...created, paper_id: paper }, { status: 201 });
  }
  if (init?.method === "PATCH") {
    storedNotes = storedNotes.map((note) => (note.id === id ? { ...note, text: String(body.text) } : note));
    const patched = storedNotes.find((note) => note.id === id);
    return Response.json({ ...patched, paper_id: paper });
  }
  if (init?.method === "DELETE") {
    storedNotes = storedNotes.filter((note) => note.id !== id);
    return Response.json({ status: "deleted" });
  }
  return Response.json(storedNotes.map((note) => ({ ...note, paper_id: paper })));
}

function paperId(): string {
  return "paper-" + ++paperCounter;
}
// One rendered page carrying a pdf.js-shaped text layer: one span per text
// item, with the spacing between items left to layout.
function renderPage(page: number, ...items: string[]): HTMLElement {
  const pageEl = document.createElement("div");
  pageEl.className = "pdf-page";
  pageEl.dataset.page = String(page);
  const layer = document.createElement("div");
  layer.className = "textLayer";
  for (const item of items) {
    const span = document.createElement("span");
    span.textContent = item;
    layer.appendChild(span);
  }
  pageEl.appendChild(layer);
  document.querySelector("#pdf-pages")?.appendChild(pageEl);
  return pageEl;
}
// Focus a paper, with the viewer showing its pages unless a test says otherwise
// — `focus(next, previous)` is a switch caught mid-flight, before the outgoing
// paper's pages have been torn down.
async function focus(id: string, showing: string | null = id): Promise<void> {
  viewer = showing;
  highlights.focusHighlights(id);
  await vi.waitFor(() => expect(document.querySelector("#highlights-body .busy-line")).toBeNull());
}
function rows(): HTMLElement[] {
  return Array.from(document.querySelectorAll<HTMLElement>("#highlights-body .hl-item-wrap"));
}
function posted(): Array<Record<string, unknown>> {
  return vi
    .mocked(fetch)
    .mock.calls.filter(([, init]) => (init as RequestInit | undefined)?.method === "POST")
    .map(([, init]) => JSON.parse(String((init as RequestInit).body)) as Record<string, unknown>);
}

describe("reading a page's text", () => {
  it("collapses whitespace and joins text items into one searchable string", () => {
    const page = renderPage(1, "Retrieval  over\n a corpus", "is a graph problem.");
    const layer = page.querySelector(".textLayer");
    if (!layer) throw new Error("Missing text layer");
    expect(highlights.buildTextIndex(layer).text).toBe("Retrieval over a corpus is a graph problem.");
  });
});

describe("locating a stored quote", () => {
  const TEXT = "We show that attention is all you need in this work.";

  it("finds an exact quote", () => {
    expect(highlights.locateQuote(TEXT, "attention is all you need")).toBe(13);
  });

  it("finds a quote whose whitespace no longer matches the page", () => {
    expect(highlights.locateQuote(TEXT, "  attention   is\nall you need ")).toBe(13);
  });

  it("uses the prefix to pick between repeated occurrences", () => {
    const repeated = "the first model wins. Later, the second model wins.";
    expect(highlights.locateQuote(repeated, "model wins", "the first ")).toBe(10);
    expect(highlights.locateQuote(repeated, "model wins", "the second ")).toBe(40);
  });

  it("uses the suffix when the prefix cannot separate them", () => {
    const repeated = "recall rose sharply; recall rose slowly.";
    expect(highlights.locateQuote(repeated, "recall rose", null, " sharply")).toBe(0);
    expect(highlights.locateQuote(repeated, "recall rose", null, " slowly")).toBe(21);
  });

  it("still returns a single occurrence when the context has drifted", () => {
    expect(highlights.locateQuote(TEXT, "attention", "nothing like the page")).toBe(13);
  });

  it("reports a quote the page no longer contains", () => {
    expect(highlights.locateQuote(TEXT, "convolution is all you need")).toBe(-1);
    expect(highlights.locateQuote(TEXT, "   ")).toBe(-1);
  });

  it("paints a temporary citation mark over the quoted PDF text", () => {
    const page = renderPage(4, "We show that attention", "is all you need in this work.");
    const rects = [{ left: 10, top: 20, width: 80, height: 12 } as DOMRect];
    Object.defineProperty(Range.prototype, "getClientRects", {
      configurable: true,
      value: () => rects,
    });

    expect(highlights.flashQuote(page, "attention is all you need")).toBe(true);
    expect(page.querySelector(".citationLayer .hl-rect")).not.toBeNull();
  });
});

describe("anchoring a selection", () => {
  function selectRange(page: HTMLElement, start: [number, number], end: [number, number]): Range {
    const spans = page.querySelectorAll("span");
    const range = document.createRange();
    range.setStart(spans[start[0]].firstChild as Text, start[1]);
    range.setEnd(spans[end[0]].firstChild as Text, end[1]);
    return range;
  }

  it("quotes the passage with the text on either side of it", () => {
    const page = renderPage(4, "We show that attention", "is all you need in this work.");
    const anchor = highlights.anchorFromRange(page, selectRange(page, [0, 13], [1, 15]));
    expect(anchor).toEqual({
      page: 4,
      quote: "attention is all you need",
      prefix: "We show that ",
      suffix: " in this work.",
    });
  });

  it("trims a selection that overshot into whitespace", () => {
    const page = renderPage(2, "alpha beta gamma");
    expect(highlights.anchorFromRange(page, selectRange(page, [0, 5], [0, 11]))?.quote).toBe("beta");
  });

  it("posts the anchor and the chosen tag, then lists the highlight", async () => {
    const id = paperId();
    await focus(id);
    const page = renderPage(4, "We show that attention", "is all you need in this work.");
    const selection = window.getSelection();
    selection?.removeAllRanges();
    selection?.addRange(selectRange(page, [0, 13], [1, 15]));

    document.dispatchEvent(new MouseEvent("mouseup"));

    const bar = document.querySelector<HTMLElement>("#hl-bar");
    expect(bar?.hidden).toBe(false);
    expect(Array.from(bar?.querySelectorAll(".hl-tag") ?? []).map((b) => b.textContent)).toEqual([
      "claim",
      "method",
      "result",
      "question",
      "todo",
    ]);

    bar?.querySelector<HTMLButtonElement>('.hl-tag[data-tag="claim"]')?.click();

    await vi.waitFor(() => expect(posted()).toHaveLength(1));
    expect(posted()[0]).toEqual({
      page: 4,
      quote: "attention is all you need",
      prefix: "We show that ",
      suffix: " in this work.",
      tag: "claim",
    });
    // The toolbar retires and the row appears once the id is known.
    expect(bar?.hidden).toBe(true);
    await vi.waitFor(() => expect(rows()).toHaveLength(1));
    expect(rows()[0].querySelector(".hl-chip")?.textContent).toBe("claim");
  });

  it("refuses a selection that runs off the end of its page", async () => {
    await focus(paperId());
    const first = renderPage(1, "We show that attention");
    const second = renderPage(2, "is all you need in this work.");
    const range = document.createRange();
    range.setStart(first.querySelectorAll("span")[0].firstChild as Text, 13);
    range.setEnd(second.querySelectorAll("span")[0].firstChild as Text, 15);

    // A mark belongs to one page: rather than quote the whole tail of the first,
    // the capture is declined and no toolbar is offered.
    expect(highlights.anchorFromRange(first, range)).toBeNull();
    const selection = window.getSelection();
    selection?.removeAllRanges();
    selection?.addRange(range);
    document.dispatchEvent(new MouseEvent("mouseup"));
    expect(document.querySelector<HTMLElement>("#hl-bar")?.hidden).toBe(true);
  });

  it("keeps a captured selection through a shifted keystroke elsewhere", async () => {
    await focus(paperId());
    const page = renderPage(4, "We show that attention", "is all you need in this work.");
    const selection = window.getSelection();
    selection?.removeAllRanges();
    selection?.addRange(selectRange(page, [0, 13], [1, 15]));
    document.dispatchEvent(new MouseEvent("mouseup"));
    const bar = document.querySelector<HTMLElement>("#hl-bar");
    expect(bar?.hidden).toBe(false);

    // A capital typed in the composer: shiftKey is down, but the selection it
    // could have grown is not in the paper.
    const composer = document.querySelector<HTMLTextAreaElement>("#chat-input");
    if (!composer) throw new Error("Missing #chat-input");
    const caret = document.createRange();
    caret.selectNodeContents(composer);
    selection?.removeAllRanges();
    selection?.addRange(caret);
    composer.dispatchEvent(new KeyboardEvent("keyup", { key: "A", shiftKey: true, bubbles: true }));

    expect(bar?.hidden).toBe(false);
    bar?.querySelector<HTMLButtonElement>('.hl-tag[data-tag="claim"]')?.click();
    await vi.waitFor(() => expect(posted()).toHaveLength(1));
    expect(posted()[0].quote).toBe("attention is all you need");
  });

  // The rest of a rendered page: the canvas the glyphs are drawn on, the link
  // hitboxes, and the marks already painted. All three are siblings of the text
  // layer, and a selection boundary can land in any of them.
  function paintLayers(pageEl: HTMLElement): { link: HTMLElement; marks: HTMLElement } {
    pageEl.insertBefore(document.createElement("canvas"), pageEl.firstChild);
    const link = document.createElement("div");
    link.className = "linkLayer";
    const hitbox = document.createElement("a");
    hitbox.textContent = "[12]";
    link.appendChild(hitbox);
    pageEl.insertBefore(link, pageEl.querySelector(".textLayer"));
    const marks = document.createElement("div");
    marks.className = "highlightLayer";
    const mark = document.createElement("div");
    mark.className = "hl-mark";
    marks.appendChild(mark);
    pageEl.appendChild(marks);
    return { link, marks };
  }
  function select(range: Range): void {
    const selection = window.getSelection();
    selection?.removeAllRanges();
    selection?.addRange(range);
  }
  const barHidden = (): boolean | undefined => document.querySelector<HTMLElement>("#hl-bar")?.hidden;

  it("refuses a selection whose end landed on the page instead of in its text", async () => {
    await focus(paperId());
    const page = renderPage(1, "We show that attention", "is all you need in this work.");
    paintLayers(page);
    const range = document.createRange();
    range.setStart(page.querySelectorAll(".textLayer span")[0].firstChild as Text, 13);
    // Releasing the drag over the marks already painted on the page: an element
    // boundary with no text after it, which used to resolve to the end of the
    // page and quote everything from "attention" to the bottom of it.
    range.setEnd(page, page.childNodes.length);

    expect(highlights.anchorFromRange(page, range)).toBeNull();
    select(range);
    document.dispatchEvent(new MouseEvent("mouseup"));
    expect(barHidden()).toBe(true);
  });

  it("refuses a selection that reached into the paint over the page", async () => {
    await focus(paperId());
    const page = renderPage(1, "We show that attention", "is all you need in this work.");
    const { link, marks } = paintLayers(page);
    const range = document.createRange();
    range.setStart(page.querySelectorAll(".textLayer span")[0].firstChild as Text, 13);
    range.setEnd(link.querySelectorAll("a")[0].firstChild as Text, 4);

    expect(highlights.anchorFromRange(page, range)).toBeNull();
    select(range);
    document.dispatchEvent(new MouseEvent("mouseup"));
    expect(barHidden()).toBe(true);

    // Same for a boundary in the marks: they are paint, not passage.
    const onMark = document.createRange();
    onMark.setStart(page.querySelectorAll(".textLayer span")[0].firstChild as Text, 13);
    onMark.setEnd(marks.querySelectorAll(".hl-mark")[0], 0);
    expect(highlights.anchorFromRange(page, onMark)).toBeNull();
  });

  it("refuses a select-all", async () => {
    await focus(paperId());
    const page = renderPage(1, "We show that attention", "is all you need in this work.");
    const range = document.createRange();
    range.selectNodeContents(document.body);

    expect(highlights.anchorFromRange(page, range)).toBeNull();
    select(range);
    document.dispatchEvent(new MouseEvent("mouseup"));
    expect(barHidden()).toBe(true);
  });

  it("refuses a triple-click that took the whole text layer", () => {
    const page = renderPage(3, "We show that attention", "is all you need in this work.");
    const layer = page.querySelector(".textLayer");
    if (!layer) throw new Error("Missing text layer");
    const range = document.createRange();
    range.selectNodeContents(layer);
    // A page is not a passage, however short the page is.
    expect(highlights.anchorFromRange(page, range)).toBeNull();
  });

  it("refuses a passage longer than a highlight can be", () => {
    const page = renderPage(5, "the model recovers the signal without supervision. ".repeat(20));
    const text = page.querySelectorAll("span")[0].firstChild as Text;
    const range = document.createRange();
    range.setStart(text, 0);
    range.setEnd(text, 900);
    expect(highlights.anchorFromRange(page, range)).toBeNull();

    // A passage inside the cap is still a highlight.
    range.setEnd(text, 120);
    expect(highlights.anchorFromRange(page, range)?.quote).toHaveLength(120);
  });

  it("ignores a selection that is not inside a page's text layer", async () => {
    await focus(paperId());
    const outside = document.createElement("p");
    outside.textContent = "chrome, not the paper";
    document.body.appendChild(outside);
    const range = document.createRange();
    range.selectNodeContents(outside);
    const selection = window.getSelection();
    selection?.removeAllRanges();
    selection?.addRange(range);

    document.dispatchEvent(new MouseEvent("mouseup"));

    expect(document.querySelector<HTMLElement>("#hl-bar")?.hidden).toBe(true);
    outside.remove();
  });
});

describe("painting a page", () => {
  const mark = (page: HTMLElement, id: string) => page.querySelector('.highlightLayer .hl-mark[data-hl="' + id + '"]');
  const anchor = (over: Partial<Highlight> = {}): Highlight => ({
    id: "h1",
    page: 1,
    quote: "attention is all you need",
    prefix: null,
    suffix: null,
    tag: "claim",
    ...over,
  });

  it("marks the highlights this page can account for and skips the rest", () => {
    const page = renderPage(1, "We show that attention", "is all you need in this work.");
    const found = highlights.paintPage(page, [
      anchor(),
      anchor({ id: "h2", quote: "convolution", tag: "method" }),
      anchor({ id: "h3", page: 2, quote: "in this work" }),
    ]);

    expect(found).toEqual(["h1"]);
    expect(mark(page, "h1")?.getAttribute("data-tag")).toBe("claim");
    expect(mark(page, "h2")).toBeNull(); // orphaned: the quote is gone
    expect(mark(page, "h3")).toBeNull(); // another page's highlight
  });

  it("rebuilds the layer instead of stacking marks over a re-render", () => {
    const page = renderPage(1, "We show that attention", "is all you need in this work.");
    highlights.paintPage(page, [anchor()]);
    highlights.paintPage(page, [anchor()]);
    expect(page.querySelectorAll(".highlightLayer")).toHaveLength(1);
    expect(page.querySelectorAll(".hl-mark")).toHaveLength(1);
  });

  it("adds no layer to a page with no marks to paint", () => {
    const page = renderPage(1, "We show that attention");
    expect(highlights.paintPage(page, [anchor({ quote: "nowhere on this page" })])).toEqual([]);
    expect(page.querySelector(".highlightLayer")).toBeNull();
  });
});

describe("the highlights pane", () => {
  const CLAIM: Highlight = {
    id: "h1",
    page: 2,
    quote: "attention is all you need",
    prefix: null,
    suffix: null,
    tag: "claim",
  };
  const TODO: Highlight = { id: "h2", page: 7, quote: "check the ablation", prefix: null, suffix: null, tag: "todo" };

  it("lists a row per highlight with its tag, quote and page", async () => {
    stored = [CLAIM, TODO];
    await focus(paperId());

    expect(rows()).toHaveLength(2);
    expect(rows()[0].querySelector(".hl-chip")?.textContent).toBe("claim");
    expect(rows()[0].querySelector(".hl-quote")?.textContent).toBe("attention is all you need");
    expect(rows()[0].querySelector(".hl-page")?.textContent).toBe("2");
    expect(rows()[1].querySelector(".hl-chip")?.textContent).toBe("todo");
  });

  it("says so when there is nothing highlighted yet", async () => {
    await focus(paperId());
    expect(rows()).toHaveLength(0);
    expect(document.querySelector("#highlights-body .state-quiet")?.textContent).toContain("No highlights yet");
  });

  it("jumps to the page a row was made on", async () => {
    stored = [CLAIM, TODO];
    await focus(paperId());
    rows()[1].querySelector<HTMLButtonElement>(".hl-row")?.click();
    expect(jumps).toEqual([7]);
  });

  it("deletes a highlight at once and says so", async () => {
    stored = [CLAIM, TODO];
    await focus(paperId());
    rows()[0].querySelector<HTMLButtonElement>(".hl-del")?.click();

    // The row is gone before the request settles — a highlight is cheap to remake.
    expect(rows().map((row) => row.dataset.hl)).toEqual(["h2"]);
    await vi.waitFor(() => expect(document.querySelector("#toast")?.textContent).toBe("Highlight deleted."));
    expect(
      vi
        .mocked(fetch)
        .mock.calls.filter(([, init]) => (init as RequestInit | undefined)?.method === "DELETE")
        .map(([url]) => String(url)),
    ).toEqual([expect.stringMatching(/\/highlights\/h1$/)]);
  });

  it("re-tags a highlight from its chip, and repaints the mark", async () => {
    stored = [CLAIM];
    await focus(paperId());
    const page = renderPage(2, "We show that attention is all you need in this work.");
    highlights.paintPageHighlights(page);
    expect(page.querySelector(".hl-mark")?.getAttribute("data-tag")).toBe("claim");
    expect(rows()[0].querySelector(".hl-tagpick")).toBeNull();

    rows()[0].querySelector<HTMLButtonElement>(".hl-chip")?.click();
    const picker = rows()[0].querySelector(".hl-tagpick");
    expect(Array.from(picker?.querySelectorAll(".hl-tag") ?? []).map((b) => b.textContent)).toEqual([
      "claim",
      "method",
      "result",
      "question",
      "todo",
    ]);

    picker?.querySelector<HTMLButtonElement>('.hl-tag[data-tag="result"]')?.click();

    // Applied at once, like a delete: the chip, the mark and the picker all
    // settle before the request does.
    expect(rows()[0].querySelector(".hl-chip")?.textContent).toBe("result");
    expect(rows()[0].querySelector(".hl-tagpick")).toBeNull();
    expect(page.querySelector(".hl-mark")?.getAttribute("data-tag")).toBe("result");
    await vi.waitFor(() =>
      expect(
        vi.mocked(fetch).mock.calls.filter(([, init]) => (init as RequestInit | undefined)?.method === "PATCH"),
      ).toHaveLength(1),
    );
    const [url, init] = vi
      .mocked(fetch)
      .mock.calls.filter(([, request]) => (request as RequestInit | undefined)?.method === "PATCH")[0];
    expect(String(url)).toMatch(/\/highlights\/h1$/);
    expect(JSON.parse(String((init as RequestInit).body))).toEqual({ tag: "result" });
  });

  it("closes the tag picker without writing when nothing changes", async () => {
    stored = [CLAIM];
    await focus(paperId());

    rows()[0].querySelector<HTMLButtonElement>(".hl-chip")?.click();
    rows()[0].querySelector<HTMLButtonElement>('.hl-tagpick .hl-tag[data-tag="claim"]')?.click();
    expect(rows()[0].querySelector(".hl-tagpick")).toBeNull();

    // And pressing the chip twice is a change of mind about opening it.
    rows()[0].querySelector<HTMLButtonElement>(".hl-chip")?.click();
    expect(rows()[0].querySelector(".hl-tagpick")).not.toBeNull();
    rows()[0].querySelector<HTMLButtonElement>(".hl-chip")?.click();
    expect(rows()[0].querySelector(".hl-tagpick")).toBeNull();
    expect(
      vi.mocked(fetch).mock.calls.filter(([, init]) => (init as RequestInit | undefined)?.method === "PATCH"),
    ).toEqual([]);
  });

  it("offers delete on every row without waiting to be hovered", async () => {
    stored = [CLAIM, TODO];
    await focus(paperId());
    // The affordance is part of the row, not of its hover state.
    for (const row of rows()) {
      const remove = row.querySelector<HTMLButtonElement>(".hl-del");
      expect(remove?.getAttribute("aria-label")).toBe("Delete this highlight");
      expect(remove?.hidden).toBe(false);
    }
  });

  it("keeps listing a highlight whose quote the page has lost, and marks it", async () => {
    stored = [CLAIM];
    await focus(paperId());
    const page = renderPage(2, "the text was re-parsed and reads differently now");

    highlights.paintPageHighlights(page);

    expect(rows()).toHaveLength(1);
    expect(rows()[0].dataset.orphan).toBe("true");
    expect(rows()[0].title).toContain("no longer in the PDF");
    expect(page.querySelector(".highlightLayer")).toBeNull();
  });

  it("says nothing about the next paper's quotes while the last paper is on screen", async () => {
    const outgoing = paperId();
    await focus(outgoing);
    renderPage(2, "the words of the paper being left behind");

    // The switch caught mid-flight: the next paper's list has arrived, its pages
    // have not. They are the only pages that can account for its quotes.
    stored = [CLAIM];
    await focus(paperId(), outgoing);

    expect(rows()).toHaveLength(1);
    expect(rows()[0].dataset.orphan).toBe("false");
    expect(document.querySelector("#pdf-pages .highlightLayer")).toBeNull();
  });

  it("forgets where a re-ingested paper's quotes were, orphan marks and all", async () => {
    const id = paperId();
    stored = [CLAIM];
    await focus(id);
    const page = renderPage(2, "nothing like the passage that was highlighted");
    highlights.paintPageHighlights(page);
    expect(rows()[0].dataset.orphan).toBe("true");

    // Re-uploading moves the text: the old verdict is not evidence about the new
    // parse, and the pages it was reached from are gone.
    document.querySelector("#pdf-pages")?.replaceChildren();
    viewer = null;
    highlights.forgetHighlights(id);

    await vi.waitFor(() => expect(rows()[0]?.dataset.orphan).toBe("false"));
  });

  it("clears the pane and its toggle when no paper is focused", async () => {
    stored = [CLAIM];
    await focus(paperId());
    highlights.setHighlightsOpen(true);
    expect(document.querySelector<HTMLElement>("#highlights")?.hidden).toBe(false);
    expect(refits).toBeGreaterThan(0);

    highlights.focusHighlights(null);

    expect(document.querySelector<HTMLElement>("#highlights")?.hidden).toBe(true);
    expect(document.querySelector<HTMLElement>("#highlights-toggle")?.hidden).toBe(true);
    expect(rows()).toHaveLength(0);
  });
});

describe("notes in the highlights pane", () => {
  const CLAIM: Highlight = {
    id: "h1",
    page: 2,
    quote: "attention is all you need",
    prefix: null,
    suffix: null,
    tag: "claim",
  };

  function composer(): HTMLTextAreaElement {
    const editor = document.querySelector<HTMLTextAreaElement>("#highlights-body .note-new .note-input");
    if (!editor) throw new Error("Missing the note composer");
    return editor;
  }
  function noteRows(): HTMLElement[] {
    return Array.from(document.querySelectorAll<HTMLElement>("#highlights-body .note-list .note-item"));
  }
  // Typing into an editor and clicking away, which is how a note is saved.
  function write(editor: HTMLTextAreaElement, text: string): void {
    editor.value = text;
    editor.dispatchEvent(new Event("input"));
    editor.dispatchEvent(new Event("blur"));
  }
  function requests(method: string): Array<{ url: string; body: Record<string, unknown> }> {
    return vi
      .mocked(fetch)
      .mock.calls.filter(([, init]) => (init as RequestInit | undefined)?.method === method)
      .map(([url, init]) => {
        const body = (init as RequestInit).body;
        return { url: String(url), body: body ? (JSON.parse(String(body)) as Record<string, unknown>) : {} };
      });
  }

  it("offers a composer for a note on the paper as a whole", async () => {
    await focus(paperId());
    expect(composer().placeholder).toContain("Note on this paper");

    write(composer(), "  the framing is the contribution  ");

    // Sent trimmed and with no highlight to hang on, then listed as its own row.
    await vi.waitFor(() => expect(noteRows()).toHaveLength(1));
    expect(requests("POST").map((request) => request.body)).toEqual([{ text: "the framing is the contribution" }]);
    expect(noteRows()[0].querySelector(".hl-note")?.textContent).toBe("the framing is the contribution");
    // The composer is empty again, ready for the next thought.
    expect(composer().value).toBe("");
  });

  it("saves a note on Cmd-Enter without waiting for a click away", async () => {
    await focus(paperId());
    const editor = composer();
    editor.value = "worth revisiting";
    editor.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", metaKey: true, bubbles: true }));
    editor.dispatchEvent(new Event("blur"));

    await vi.waitFor(() => expect(requests("POST")).toHaveLength(1));
    expect(requests("POST")[0].body).toEqual({ text: "worth revisiting" });
  });

  it("writes nothing for an empty note, or for one abandoned with Escape", async () => {
    await focus(paperId());
    write(composer(), "   ");
    expect(requests("POST")).toEqual([]);

    const editor = composer();
    editor.value = "second thoughts";
    editor.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
    editor.dispatchEvent(new Event("blur"));
    expect(requests("POST")).toEqual([]);
    expect(noteRows()).toHaveLength(0);
  });

  it("notes a highlight, and shows the note under its quote", async () => {
    stored = [CLAIM];
    await focus(paperId());
    const row = rows()[0];
    expect(row.querySelector(".hl-note")).toBeNull();

    row.querySelector<HTMLButtonElement>(".hl-note-add")?.click();
    const editor = row.querySelector<HTMLTextAreaElement>(".note-input");
    if (!editor) throw new Error("Pressing the affordance must open an editor");
    write(editor, "overstated for the data shown");

    await vi.waitFor(() =>
      expect(rows()[0].querySelector(".hl-note")?.textContent).toBe("overstated for the data shown"),
    );
    expect(requests("POST").map((request) => request.body)).toEqual([
      { text: "overstated for the data shown", highlight_id: "h1" },
    ]);
    // A noted highlight is not a standalone note.
    expect(noteRows()).toHaveLength(0);
  });

  it("edits a note in place", async () => {
    storedNotes = [{ id: "n9", highlight_id: null, text: "first pass" }];
    await focus(paperId());
    expect(noteRows()).toHaveLength(1);

    noteRows()[0].querySelector<HTMLElement>(".hl-note")?.click();
    const editor = noteRows()[0].querySelector<HTMLTextAreaElement>(".note-input");
    if (!editor) throw new Error("Clicking a note must open an editor");
    expect(editor.value).toBe("first pass");
    write(editor, "second pass");

    await vi.waitFor(() => expect(noteRows()[0].querySelector(".hl-note")?.textContent).toBe("second pass"));
    expect(requests("PATCH").map((request) => request.body)).toEqual([{ text: "second pass" }]);
    expect(requests("PATCH")[0].url).toMatch(/\/notes\/n9$/);
  });

  it("does not write when an edit changes nothing", async () => {
    storedNotes = [{ id: "n9", highlight_id: null, text: "unchanged" }];
    await focus(paperId());
    noteRows()[0].querySelector<HTMLElement>(".hl-note")?.click();
    const editor = noteRows()[0].querySelector<HTMLTextAreaElement>(".note-input");
    editor?.dispatchEvent(new Event("blur"));

    expect(requests("PATCH")).toEqual([]);
    expect(noteRows()[0].querySelector(".hl-note")?.textContent).toBe("unchanged");
  });

  it("deletes a note at once and says so", async () => {
    storedNotes = [
      { id: "n1", highlight_id: null, text: "keep" },
      { id: "n2", highlight_id: null, text: "drop" },
    ];
    await focus(paperId());

    noteRows()[1].querySelector<HTMLButtonElement>(".hl-del")?.click();

    // Gone before the request settles, like a highlight.
    expect(noteRows().map((row) => row.dataset.note)).toEqual(["n1"]);
    await vi.waitFor(() => expect(document.querySelector("#toast")?.textContent).toBe("Note deleted."));
    expect(requests("DELETE").map((request) => request.url)).toEqual([expect.stringMatching(/\/notes\/n2$/)]);
  });

  it("keeps a note whose highlight was deleted, as a note on the paper", async () => {
    stored = [CLAIM];
    storedNotes = [{ id: "n1", highlight_id: "h1", text: "the thinking outlives the passage" }];
    await focus(paperId());
    expect(noteRows()).toHaveLength(0);

    rows()[0].querySelector<HTMLButtonElement>(".hl-del")?.click();

    expect(rows()).toHaveLength(0);
    expect(noteRows().map((row) => row.querySelector(".hl-note")?.textContent)).toEqual([
      "the thinking outlives the passage",
    ]);
  });
});
