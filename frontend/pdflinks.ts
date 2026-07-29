// Clickable link annotations for the PDF viewer: the file's own citation
// markers, cross-references, and URLs, laid over the canvas as invisible
// anchors. Internal destinations go through the viewer's jump helper.

export interface LinkViewport {
  convertToViewportRectangle(rect: number[]): number[];
}
export interface LinkPage {
  getAnnotations(): Promise<unknown[]>;
}
export interface LinkDocument {
  getDestination(id: string): Promise<unknown[] | null>;
  getPageIndex(ref: unknown): Promise<number>;
}
// A resolved destination: 1-based page, plus a PDF user-space y when the
// destination carries one (null means "the top of the page").
export interface LinkTarget {
  page: number;
  y: number | null;
}
export interface LinkBox {
  left: number;
  top: number;
  width: number;
  height: number;
}

function record(value: unknown): Record<string, unknown> | null {
  return value !== null && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}
function rect4(value: unknown): number[] | null {
  return Array.isArray(value) && value.length >= 4 && value.every((v) => typeof v === "number" && Number.isFinite(v))
    ? (value as number[])
    : null;
}

// An annotation rect (PDF user space, corners in either order) as a CSS box on
// the page as currently rendered.
export function annotationBox(viewport: LinkViewport, rect: unknown): LinkBox | null {
  const source = rect4(rect);
  if (!source) return null;
  const projected = rect4(viewport.convertToViewportRectangle(source));
  if (!projected) return null;
  const [x1, y1, x2, y2] = projected;
  const width = Math.abs(x2 - x1);
  const height = Math.abs(y2 - y1);
  if (width <= 0 || height <= 0) return null;
  return { left: Math.min(x1, x2), top: Math.min(y1, y2), width, height };
}

// Explicit destinations look like [pageRef, {name: "XYZ"}, x, y, zoom]; only
// the flavours that pin a vertical position carry a y worth honouring.
function destinationY(dest: unknown[]): number | null {
  const kind = record(dest[1])?.name;
  const y = kind === "XYZ" ? dest[3] : kind === "FitH" || kind === "FitBH" ? dest[2] : null;
  return typeof y === "number" && Number.isFinite(y) ? y : null;
}

// Resolve a link's `dest` — a named destination or an explicit array — to a page.
export async function resolveDestination(doc: LinkDocument, dest: unknown): Promise<LinkTarget | null> {
  const explicit = typeof dest === "string" ? await doc.getDestination(dest) : dest;
  if (!Array.isArray(explicit) || explicit.length === 0) return null;
  const first = explicit[0];
  const index = typeof first === "number" ? first : await doc.getPageIndex(first);
  if (!Number.isInteger(index) || index < 0) return null;
  return { page: index + 1, y: destinationY(explicit) };
}

// The overlay for one rendered page, or null when the page has no links.
export async function buildLinkLayer(
  page: LinkPage,
  viewport: LinkViewport,
  doc: LinkDocument,
  jump: (target: LinkTarget) => void,
): Promise<HTMLDivElement | null> {
  let annotations: unknown[];
  try {
    annotations = await page.getAnnotations();
  } catch {
    return null; // annotations unavailable; the page still renders
  }
  const layer = document.createElement("div");
  layer.className = "linkLayer";
  for (const raw of annotations) {
    const annotation = record(raw);
    if (!annotation || annotation.subtype !== "Link") continue;
    const box = annotationBox(viewport, annotation.rect);
    if (!box) continue;
    const url = typeof annotation.url === "string" ? annotation.url : "";
    const dest = annotation.dest;
    const anchor = document.createElement("a");
    if (url) {
      anchor.href = url;
      anchor.target = "_blank";
      anchor.rel = "noopener noreferrer";
      anchor.title = url;
      anchor.dataset.link = "external";
    } else if (dest !== null && dest !== undefined) {
      anchor.href = "#";
      anchor.dataset.link = "internal";
      anchor.addEventListener("click", (event) => {
        event.preventDefault();
        resolveDestination(doc, dest).then(
          (target) => {
            if (target) jump(target);
          },
          () => {
            /* an unresolvable destination stays put */
          },
        );
      });
    } else continue; // an action we cannot follow (launch, remote GoTo, JavaScript)
    anchor.style.left = box.left + "px";
    anchor.style.top = box.top + "px";
    anchor.style.width = box.width + "px";
    anchor.style.height = box.height + "px";
    layer.appendChild(anchor);
  }
  return layer.childElementCount ? layer : null;
}
