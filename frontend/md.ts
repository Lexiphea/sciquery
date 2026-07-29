// Tiny safe markdown renderer for model output.
import { esc } from "./dom.js";

type MarkerValidator = (marker: string) => boolean;

function inline(text: string, validMarker?: MarkerValidator): string {
  let out = esc(text);
  out = out.replace(/`([^`]+)`/g, "<code>$1</code>");
  out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  out = out.replace(/(^|[\s(])\*([^*\s][^*]*)\*/g, "$1<em>$2</em>");
  out = out.replace(/\[S(\d+)\]/g, (_match: string, n: string) => {
    const marker = "S" + n;
    const valid = !validMarker || validMarker(marker);
    if (!valid) return '<span class="cite invalid" title="Unresolved citation">[' + marker + "]</span>";
    return '<button type="button" class="cite" data-marker="' + marker + '">[' + marker + "]</button>";
  });
  return out;
}

export function renderMarkdown(
  text: string | null | undefined,
  options: { validMarker?: MarkerValidator } = {},
): string {
  const { validMarker } = options;
  const blocks = String(text || "")
    .replace(/\r\n/g, "\n")
    .split(/\n{2,}/);
  return blocks
    .map((block) => {
      const fence = block.match(/^```[^\n]*\n?([\s\S]*?)\n?```\s*$/);
      if (fence) return "<pre><code>" + esc(fence[1]) + "</code></pre>";

      const lines = block.split("\n");
      const isBullet = (line: string) => /^\s*[-*]\s+/.test(line);
      const isNumbered = (line: string) => /^\s*\d+[.)]\s+/.test(line);
      if (lines.some(isBullet) && lines.every((line) => isBullet(line) || !line.trim())) {
        return (
          "<ul>" +
          lines
            .filter(isBullet)
            .map((line) => "<li>" + inline(line.replace(/^\s*[-*]\s+/, ""), validMarker) + "</li>")
            .join("") +
          "</ul>"
        );
      }
      if (lines.some(isNumbered) && lines.every((line) => isNumbered(line) || !line.trim())) {
        return (
          "<ol>" +
          lines
            .filter(isNumbered)
            .map((line) => "<li>" + inline(line.replace(/^\s*\d+[.)]\s+/, ""), validMarker) + "</li>")
            .join("") +
          "</ol>"
        );
      }
      const heading = block.match(/^\s*#{1,6}\s+(.*)$/);
      if (heading && lines.length === 1) return "<h4>" + inline(heading[1], validMarker) + "</h4>";
      return "<p>" + lines.map((line) => inline(line, validMarker)).join("<br>") + "</p>";
    })
    .join("");
}
