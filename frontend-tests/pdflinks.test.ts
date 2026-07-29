import { expect, it, vi } from "vitest";

import { annotationBox, buildLinkLayer, resolveDestination } from "../frontend/pdflinks.js";

// PDF user space grows upwards, so a projected rect comes back with its corners
// vertically flipped — the same shape PDF.js hands back for a 792pt page.
const viewport = { convertToViewportRectangle: (r: number[]) => [r[0], 792 - r[1], r[2], 792 - r[3]] };

it("normalises a flipped annotation rect into a CSS box", () => {
  expect(annotationBox(viewport, [100, 700, 140, 712])).toEqual({ left: 100, top: 80, width: 40, height: 12 });
});

it("drops rects that are malformed or have no area", () => {
  expect(annotationBox(viewport, [100, 700, 100, 700])).toBeNull();
  expect(annotationBox(viewport, [100, 700, 140])).toBeNull();
  expect(annotationBox(viewport, "10 20 30 40")).toBeNull();
});

it("resolves a named destination to a page and its y-offset", async () => {
  const doc = {
    getDestination: async () => [{ num: 12, gen: 0 }, { name: "XYZ" }, 72, 640, null],
    getPageIndex: async () => 8,
  };

  expect(await resolveDestination(doc, "cite.attention")).toEqual({ page: 9, y: 640 });
});

it("keeps the page but drops the offset for destinations that do not pin one", async () => {
  const doc = { getDestination: async () => null, getPageIndex: async () => 3 };

  expect(await resolveDestination(doc, [{ num: 4, gen: 0 }, { name: "Fit" }])).toEqual({ page: 4, y: null });
  expect(await resolveDestination(doc, "missing.dest")).toBeNull();
});

it("overlays link annotations and follows an internal citation on click", async () => {
  const jump = vi.fn();
  const doc = {
    getDestination: async () => [{ num: 12, gen: 0 }, { name: "XYZ" }, 72, 640, null],
    getPageIndex: async () => 8,
  };
  const page = {
    getAnnotations: async () => [
      { subtype: "Link", rect: [100, 700, 140, 712], dest: "cite.attention" },
      { subtype: "Link", rect: [200, 600, 300, 612], url: "https://arxiv.org/abs/1706.03762" },
      { subtype: "Link", rect: [10, 10, 20, 20] }, // an action we cannot follow
      { subtype: "Widget", rect: [0, 0, 50, 50], url: "https://example.com" },
    ],
  };

  const layer = await buildLinkLayer(page, viewport, doc, jump);

  const links = layer?.querySelectorAll("a") ?? [];
  expect(links).toHaveLength(2);
  const [internal, external] = links;
  expect(internal.dataset.link).toBe("internal");
  expect(internal.style.left).toBe("100px");
  expect(internal.style.height).toBe("12px");
  expect(external.target).toBe("_blank");
  expect(external.rel).toBe("noopener noreferrer");
  expect(external.href).toBe("https://arxiv.org/abs/1706.03762");

  internal.click();

  await vi.waitFor(() => expect(jump).toHaveBeenCalledWith({ page: 9, y: 640 }));
});

it("returns no layer when the page has no links", async () => {
  const doc = { getDestination: async () => null, getPageIndex: async () => 0 };

  expect(await buildLinkLayer({ getAnnotations: async () => [] }, viewport, doc, vi.fn())).toBeNull();
  expect(
    await buildLinkLayer(
      {
        getAnnotations: () => Promise.reject(new Error("no annotations")),
      },
      viewport,
      doc,
      vi.fn(),
    ),
  ).toBeNull();
});
