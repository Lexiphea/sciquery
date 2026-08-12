import { describe, expect, it } from "vitest";

import { renderMarkdown } from "../frontend/md.js";

const parsed = (markdown: string): HTMLElement => {
  const root = document.createElement("div");
  root.innerHTML = renderMarkdown(markdown);
  return root;
};

describe("renderMarkdown", () => {
  it("renders headings, paragraphs, rules, quotes and fenced code", () => {
    const root = parsed("### Findings\n\nText\n\n> quote\n\n---\n\n```py\nx = 1\n```");
    expect(root.querySelector("h3")?.textContent).toBe("Findings");
    expect(root.querySelector("blockquote")?.textContent).toContain("quote");
    expect(root.querySelector("hr")).not.toBeNull();
    expect(root.querySelector("pre code")?.textContent).toBe("x = 1\n");
  });

  it("renders nested lists, emphasis, code and links", () => {
    const root = parsed("- **bold**\n  - *nested* and `code`\n\n[paper](https://example.test)");
    expect(root.querySelector("ul ul")?.textContent).toContain("nested");
    expect(root.querySelector("strong")?.textContent).toBe("bold");
    expect(root.querySelector("code")?.textContent).toBe("code");
    expect(root.querySelector("a")?.getAttribute("href")).toBe("https://example.test");
  });

  it("renders GFM tables, strikethrough and task lists", () => {
    const root = parsed("| Area | Score |\n|---|---:|\n| Reasoning | **93.5** |\n\n~~old~~\n\n- [x] checked");
    expect(root.querySelector("table")).not.toBeNull();
    expect(root.querySelector("th")?.textContent).toBe("Area");
    expect(root.querySelector("td")?.textContent).toBe("Reasoning");
    expect(root.querySelector("strong")?.textContent).toBe("93.5");
    expect(root.querySelector("del")?.textContent).toBe("old");
    expect(root.querySelector<HTMLInputElement>('input[type="checkbox"]')?.checked).toBe(true);
  });

  it("renders inline and display LaTeX", () => {
    const root = parsed("Project \\(x\\) to \\(z\\), use $y_i$.\n\n$$E = mc^2$$");
    expect(root.querySelectorAll(".katex").length).toBeGreaterThanOrEqual(4);
    expect(root.querySelector(".katex-display")).not.toBeNull();
    expect(root.textContent).not.toContain("\\(x\\)");
    expect(root.textContent).not.toContain("$y_i$");
  });

  it("renders citation chips and marks unresolved citations", () => {
    const root = document.createElement("div");
    root.innerHTML = renderMarkdown("See [S1], not [S9].", { validMarker: (marker) => marker === "S1" });
    expect(root.querySelector<HTMLButtonElement>('[data-marker="S1"]')?.textContent).toBe("[S1]");
    expect(root.querySelector(".cite.invalid")?.textContent).toBe("[S9]");
  });

  it("sanitizes model-supplied HTML", () => {
    const html = renderMarkdown('<img src="x" onerror="alert(1)"><script>bad()</script>');
    expect(html).not.toContain("onerror");
    expect(html).not.toContain("<script");
  });

  it("handles empty and partial streaming buffers", () => {
    expect(renderMarkdown("")).toBe("");
    expect(renderMarkdown(null)).toBe("");
    for (const text of ["### Find", "a **bo", "start `cod", "```\nx = 1"]) {
      expect(() => renderMarkdown(text)).not.toThrow();
    }
  });
});
