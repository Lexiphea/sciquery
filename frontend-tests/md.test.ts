import { describe, expect, it } from "vitest";

import { renderMarkdown } from "../frontend/md.js";

describe("renderMarkdown", () => {
  it("renders a heading that sits directly above its list", () => {
    // Models rarely leave a blank line here, and a paragraph-based split used
    // to emit the whole run as literal "### …" / "- …" text.
    const html = renderMarkdown("### Key findings\n- one\n- two");
    expect(html).toBe("<h5>Key findings</h5><ul><li>one</li><li>two</li></ul>");
  });

  it("sizes headings into two tiers", () => {
    expect(renderMarkdown("# Title")).toBe("<h4>Title</h4>");
    expect(renderMarkdown("## Section")).toBe("<h4>Section</h4>");
    expect(renderMarkdown("#### Deep")).toBe("<h5>Deep</h5>");
    // Not a heading without the space after the hashes.
    expect(renderMarkdown("#hashtag")).toBe("<p>#hashtag</p>");
  });

  it("renders bullet and ordered lists, including back to back", () => {
    expect(renderMarkdown("- a\n* b\n+ c")).toBe("<ul><li>a</li><li>b</li><li>c</li></ul>");
    expect(renderMarkdown("1. a\n2) b")).toBe("<ol><li>a</li><li>b</li></ol>");
    expect(renderMarkdown("- a\n\n1. b")).toBe("<ul><li>a</li></ul><ol><li>b</li></ol>");
  });

  it("keeps paragraphs, rules, quotes and fenced code distinct", () => {
    expect(renderMarkdown("one\ntwo")).toBe("<p>one<br>two</p>");
    expect(renderMarkdown("---")).toBe("<hr>");
    expect(renderMarkdown("> quoted\n> more")).toBe("<blockquote><p>quoted<br>more</p></blockquote>");
    expect(renderMarkdown("```py\nx = 1\n```")).toBe("<pre><code>x = 1</code></pre>");
  });

  it("does not let list or heading syntax leak out of a code fence", () => {
    expect(renderMarkdown("```\n### not a heading\n- not a list\n```")).toBe(
      "<pre><code>### not a heading\n- not a list</code></pre>",
    );
  });

  it("renders inline LaTeX without exposing raw delimiters", () => {
    expect(renderMarkdown("Project \\(x\\) to \\(z\\), then use $y_i$.")).toBe(
      '<p>Project <span class="math">x</span> to <span class="math">z</span>, then use <span class="math">y<sub>i</sub></span>.</p>',
    );
  });

  it("renders inline emphasis, code and citation chips", () => {
    expect(renderMarkdown("a **b** and *c* and `d`")).toBe(
      "<p>a <strong>b</strong> and <em>c</em> and <code>d</code></p>",
    );
    expect(renderMarkdown("see [S4]")).toContain('<button type="button" class="cite" data-marker="S4">[S4]</button>');
  });

  it("marks citations the answer cannot resolve", () => {
    const html = renderMarkdown("[S1] and [S9]", { validMarker: (marker) => marker === "S1" });
    expect(html).toContain('data-marker="S1"');
    expect(html).toContain('<span class="cite invalid" title="Unresolved citation">[S9]</span>');
  });

  it("escapes HTML in model output", () => {
    expect(renderMarkdown("<img src=x onerror=alert(1)>")).toBe("<p>&lt;img src=x onerror=alert(1)&gt;</p>");
    expect(renderMarkdown("- <script>bad</script>")).toBe("<ul><li>&lt;script&gt;bad&lt;/script&gt;</li></ul>");
  });

  it("handles the empty and blank cases", () => {
    expect(renderMarkdown("")).toBe("");
    expect(renderMarkdown(null)).toBe("");
    expect(renderMarkdown("\n\n  \n")).toBe("");
  });

  describe("partial buffers, as rendered mid-stream", () => {
    it("shapes each block as soon as its line lands", () => {
      // Every prefix of this answer must render without throwing or leaking
      // raw markdown for the blocks that are already complete.
      const answer = "### Findings\n\nThe effect holds [S1].\n\n- first\n- second\n\n```\ncode\n```\n";
      for (let i = 1; i <= answer.length; i += 1) {
        expect(() => renderMarkdown(answer.slice(0, i))).not.toThrow();
      }
      expect(renderMarkdown("### Find")).toBe("<h5>Find</h5>");
      expect(renderMarkdown("### Findings\n\n- fir")).toBe("<h5>Findings</h5><ul><li>fir</li></ul>");
    });

    it("leaves an unclosed span as literal text rather than dropping it", () => {
      expect(renderMarkdown("a **bo")).toBe("<p>a **bo</p>");
      expect(renderMarkdown("a **bold**")).toBe("<p>a <strong>bold</strong></p>");
      expect(renderMarkdown("start `cod")).toBe("<p>start `cod</p>");
    });

    it("renders an unterminated code fence as code", () => {
      expect(renderMarkdown("```\nx = 1")).toBe("<pre><code>x = 1</code></pre>");
    });
  });
});
