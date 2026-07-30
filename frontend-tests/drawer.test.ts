import { readFileSync } from "node:fs";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { scrim } from "../frontend/dom.js";
import {
  bibtex,
  citeKey,
  closeDrawer,
  drawerIsOpen,
  filterByIntent,
  intentCounts,
  openAccessUrl,
  openPaperDrawer,
} from "../frontend/drawer.js";

const shell = readFileSync("src/sciquery/api/static/index.html", "utf8");

const paper = {
  paper_id: "p1",
  title: "Attention Is All You Need",
  authors: ["Ashish Vaswani", "Noam Shazeer"],
  year: 2017,
};

describe("bibtex", () => {
  it("emits @article once a venue or DOI exists, with the journal field", () => {
    const entry = bibtex({ ...paper, venue: "NeurIPS", doi: "10.1000/xyz" });
    expect(entry).toBe(
      "@article{vaswani2017attention,\n" +
        "  title = {Attention Is All You Need},\n" +
        "  author = {Ashish Vaswani and Noam Shazeer},\n" +
        "  journal = {NeurIPS},\n" +
        "  year = {2017},\n" +
        "  doi = {10.1000/xyz}\n" +
        "}",
    );
    // A DOI alone is enough to make it published work.
    expect(bibtex({ ...paper, doi: "10.1000/xyz" }).startsWith("@article{")).toBe(true);
  });

  it("emits @misc with arXiv's eprint pair for an unpublished preprint", () => {
    const entry = bibtex({ ...paper, arxiv_id: "1706.03762", source_url: "https://arxiv.org/abs/1706.03762" });
    expect(entry).toBe(
      "@misc{vaswani2017attention,\n" +
        "  title = {Attention Is All You Need},\n" +
        "  author = {Ashish Vaswani and Noam Shazeer},\n" +
        "  year = {2017},\n" +
        "  eprint = {1706.03762},\n" +
        "  archivePrefix = {arXiv},\n" +
        "  url = {https://arxiv.org/abs/1706.03762}\n" +
        "}",
    );
  });

  it("carries the eprint pair into @article too, and omits fields we do not have", () => {
    const entry = bibtex({ paper_id: "p2", title: "Solo", venue: "ICML", arxiv_id: "2401.00001" });
    expect(entry).toContain("eprint = {2401.00001}");
    expect(entry).toContain("archivePrefix = {arXiv}");
    expect(entry).not.toContain("author");
    expect(entry).not.toContain("year");
    expect(entry).not.toContain("doi");
    expect(entry).not.toContain("url");
  });

  it("escapes BibTeX markup characters in one pass, preserving the title otherwise", () => {
    const entry = bibtex({
      paper_id: "p3",
      title: "100% C_4 & {Beyond}: a\\b ~ x^2 $z$ #tag",
      authors: ["Ann Lee"],
      year: 2020,
    });
    expect(entry).toContain(
      "title = {100\\% C\\_4 \\& \\{Beyond\\}: a\\textbackslash{}b \\textasciitilde{} x\\textasciicircum{}2 \\$z\\$ \\#tag}",
    );
    // The braces introduced by \textbackslash{} must not be escaped in turn.
    expect(entry).not.toContain("\\textbackslash\\{\\}");
  });
});

describe("citeKey", () => {
  it("folds accents and drops punctuation, lowercasing throughout", () => {
    expect(citeKey({ paper_id: "p", title: "Émile: A Model", authors: ["Émile Zöllner"], year: 1999 })).toBe(
      "zollner1999emile",
    );
  });

  it("folds Latin letters that carry no combining mark", () => {
    expect(citeKey({ paper_id: "p", title: "Łódź Notes", authors: ["Kristian Sørensen"], year: 2001 })).toBe(
      "sorensen2001lodz",
    );
    expect(citeKey({ paper_id: "p", title: "Straße", authors: ["Weiß"], year: 2001 })).toBe("weiss2001strasse");
  });

  it("reads a last name from either author-name order", () => {
    expect(citeKey({ paper_id: "p", title: "Deep Nets", authors: ["Hinton, Geoffrey E."], year: 2012 })).toBe(
      "hinton2012deep",
    );
  });

  it("skips a leading title token with no letters or digits in it", () => {
    expect(citeKey({ paper_id: "p", title: "— On Scaling", authors: ["Jane Roe"], year: 2023 })).toBe("roe2023on");
  });

  it("falls back to the paper id when there is nothing else to key on", () => {
    expect(citeKey({ paper_id: "arXiv:2401.00001", title: "" })).toBe("arxiv240100001");
  });
});

const rows = [
  { intent: "background" },
  { intent: "contradiction" },
  { intent: "method" },
  { intent: "contradiction" },
  { intent: null },
  { intent: "limitation" },
];

describe("intentCounts", () => {
  it("counts only the intents present and leads with the adversarial ones", () => {
    expect(intentCounts(rows)).toEqual([
      { intent: "contradiction", count: 2 },
      { intent: "limitation", count: 1 },
      { intent: "method", count: 1 },
      { intent: "background", count: 1 },
    ]);
  });

  it("has nothing to offer when no row was labelled", () => {
    expect(intentCounts([{ intent: null }, {}, { intent: "  " }])).toEqual([]);
  });

  it("sorts intents it does not know after the known ones, alphabetically", () => {
    expect(intentCounts([{ intent: "zeta" }, { intent: "alpha" }, { intent: "method" }])).toEqual([
      { intent: "method", count: 1 },
      { intent: "alpha", count: 1 },
      { intent: "zeta", count: 1 },
    ]);
  });
});

describe("filterByIntent", () => {
  it("passes everything through when nothing is toggled on", () => {
    expect(filterByIntent(rows, new Set())).toBe(rows);
  });

  it("keeps rows matching any active intent — the chips are a union, not an and", () => {
    expect(filterByIntent(rows, new Set(["contradiction"]))).toEqual([
      { intent: "contradiction" },
      { intent: "contradiction" },
    ]);
    expect(filterByIntent(rows, new Set(["limitation", "method"]))).toEqual([
      { intent: "method" },
      { intent: "limitation" },
    ]);
  });

  it("drops unlabelled rows once a filter is on", () => {
    expect(filterByIntent([{ intent: null }, { intent: "method" }], new Set(["method"]))).toEqual([
      { intent: "method" },
    ]);
  });
});

describe("openAccessUrl", () => {
  it("links a remote provider PDF over either http scheme", () => {
    expect(openAccessUrl({ paper_id: "p1", pdf_url: "https://arxiv.org/pdf/1706.03762" })).toBe(
      "https://arxiv.org/pdf/1706.03762",
    );
    expect(openAccessUrl({ paper_id: "p1", pdf_url: "http://example.org/a.pdf" })).toBe("http://example.org/a.pdf");
  });

  it("refuses any other scheme, so a provider value can never become a javascript: href", () => {
    expect(openAccessUrl({ paper_id: "p1", pdf_url: "javascript:alert(1)" })).toBeNull();
    expect(openAccessUrl({ paper_id: "p1", pdf_url: "data:application/pdf;base64,AAAA" })).toBeNull();
  });

  it("ignores the filesystem paths the local_pdf adapter stores", () => {
    expect(openAccessUrl({ paper_id: "p1", pdf_url: "/Users/ada/papers/a.pdf" })).toBeNull();
    expect(openAccessUrl({ paper_id: "p1", pdf_url: "C:\\papers\\a.pdf" })).toBeNull();
    expect(openAccessUrl({ paper_id: "p1", pdf_url: null })).toBeNull();
  });

  it("still hides our own stored copy behind the canonical endpoint", () => {
    expect(openAccessUrl({ paper_id: "p 1", pdf_url: "https://sciquery.test/papers/p%201/pdf" })).toBeNull();
  });
});

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

describe("drawer open/close lifecycle", () => {
  beforeEach(() => {
    document.documentElement.innerHTML = shell;
    window.requestAnimationFrame = (callback) => window.setTimeout(callback, 0);
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const path = String(input);
        if (/\/(citations|cited-by)$/.test(path) || path.includes("/similar"))
          return Promise.resolve(Response.json([]));
        const id = path.slice("/papers/".length);
        return Promise.resolve(Response.json({ paper_id: id, title: "Paper " + id }));
      }),
    );
  });

  // The teardown closeDrawer() defers by 200ms used to fire unconditionally,
  // hiding and wiping a drawer that had been re-opened in the meantime.
  it("survives a re-open inside the close animation window", async () => {
    const drawer = document.getElementById("drawer") as HTMLElement;
    await openPaperDrawer("p1");
    expect(drawer.hidden).toBe(false);
    expect(scrim.depth).toBe(1);

    closeDrawer();
    expect(drawer.classList.contains("show")).toBe(false);
    expect(scrim.depth).toBe(0);

    await openPaperDrawer("p2"); // well inside the 200ms window
    await sleep(300); // the cancelled teardown must never land

    expect(drawer.hidden).toBe(false);
    expect(drawer.innerHTML).toContain("Paper p2");
    expect(drawer.classList.contains("show")).toBe(true);
    expect(drawerIsOpen()).toBe(true);
    expect(scrim.depth).toBe(1);

    // ...and the drawer is still closable, rather than stuck open until reload.
    closeDrawer();
    await sleep(300);
    expect(drawer.hidden).toBe(true);
    expect(drawer.innerHTML).toBe("");
    expect(drawerIsOpen()).toBe(false);
    expect(scrim.depth).toBe(0);
  });
});
