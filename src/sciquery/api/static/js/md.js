// Tiny safe markdown renderer for model output. Everything is HTML-escaped
// first; supports paragraphs, #-headings, -/* and 1. lists, **bold**,
// *italic*, `code`, fenced code blocks, and [S#] citation markers, which
// become chips (`<button class="cite" data-marker="S1">`). Callers wire the
// chips to their citation targets afterwards.

import { esc } from "./dom.js";

function inline(text, validMarker) {
  let out = esc(text);
  out = out.replace(/`([^`]+)`/g, "<code>$1</code>");
  out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  out = out.replace(/(^|[\s(])\*([^*\s][^*]*)\*/g, "$1<em>$2</em>");
  out = out.replace(/\[S(\d+)\]/g, (_, n) => {
    const marker = "S" + n;
    const valid = !validMarker || validMarker(marker);
    if (!valid) return '<span class="cite invalid" title="Unresolved citation">[' + marker + "]</span>";
    return '<button type="button" class="cite" data-marker="' + marker + '">[' + marker + "]</button>";
  });
  return out;
}

export function renderMarkdown(text, { validMarker } = {}) {
  const blocks = String(text || "").replace(/\r\n/g, "\n").split(/\n{2,}/);
  const html = blocks.map((block) => {
    const fence = block.match(/^```[^\n]*\n?([\s\S]*?)\n?```\s*$/);
    if (fence) return "<pre><code>" + esc(fence[1]) + "</code></pre>";

    const lines = block.split("\n");
    const isBullet = (l) => /^\s*[-*]\s+/.test(l);
    const isNumbered = (l) => /^\s*\d+[.)]\s+/.test(l);

    if (lines.some(isBullet) && lines.every((l) => isBullet(l) || !l.trim())) {
      const items = lines.filter(isBullet)
        .map((l) => "<li>" + inline(l.replace(/^\s*[-*]\s+/, ""), validMarker) + "</li>");
      return "<ul>" + items.join("") + "</ul>";
    }
    if (lines.some(isNumbered) && lines.every((l) => isNumbered(l) || !l.trim())) {
      const items = lines.filter(isNumbered)
        .map((l) => "<li>" + inline(l.replace(/^\s*\d+[.)]\s+/, ""), validMarker) + "</li>");
      return "<ol>" + items.join("") + "</ol>";
    }
    const h = block.match(/^\s*#{1,6}\s+(.*)$/);
    if (h && lines.length === 1) return "<h4>" + inline(h[1], validMarker) + "</h4>";
    return "<p>" + lines.map((l) => inline(l, validMarker)).join("<br>") + "</p>";
  });
  return html.join("");
}
