import { describe, expect, it } from "vitest";

import { bibtex, citeKey, filterByIntent, intentCounts } from "../frontend/drawer.js";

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
