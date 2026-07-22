// Tiny safe markdown renderer for model output. The scan is line-based, not
// paragraph-based: models write headings directly above lists with no blank
// line, and it lets any prefix of a half-streamed buffer render correctly.
import { esc } from "./dom.js";

type MarkerValidator = (marker: string) => boolean;

const FENCE = /^\s*```/;
const RULE = /^ {0,3}([-*_])(?:\s*\1){2,}\s*$/;
const HEADING = /^ {0,3}(#{1,6})\s+(.*)$/;
const BULLET = /^\s*[-*+]\s+(.*)$/;
const NUMBERED = /^\s*\d+[.)]\s+(.*)$/;
const QUOTE = /^ {0,3}>\s?(.*)$/;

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

// A line that opens any block of its own, and so ends the paragraph above it.
function startsBlock(line: string): boolean {
  return (
    FENCE.test(line) ||
    RULE.test(line) ||
    HEADING.test(line) ||
    BULLET.test(line) ||
    NUMBERED.test(line) ||
    QUOTE.test(line)
  );
}

export function renderMarkdown(
  text: string | null | undefined,
  options: { validMarker?: MarkerValidator } = {},
): string {
  const { validMarker } = options;
  const md = (value: string): string => inline(value, validMarker);
  const lines = String(text || "")
    .replace(/\r\n/g, "\n")
    .split("\n");
  const out: string[] = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) {
      i += 1;
      continue;
    }

    if (FENCE.test(line)) {
      const body: string[] = [];
      i += 1;
      while (i < lines.length && !FENCE.test(lines[i])) body.push(lines[i++]);
      i += 1; // closing fence — still missing while the block streams in
      out.push("<pre><code>" + esc(body.join("\n")) + "</code></pre>");
      continue;
    }

    if (RULE.test(line)) {
      out.push("<hr>");
      i += 1;
      continue;
    }

    const heading = line.match(HEADING);
    if (heading) {
      // Two tiers only: this answer renders inside a narrow side panel, where
      // six distinct heading sizes would be noise rather than structure.
      const tag = heading[1].length <= 2 ? "h4" : "h5";
      out.push("<" + tag + ">" + md(heading[2]) + "</" + tag + ">");
      i += 1;
      continue;
    }

    const listTag = BULLET.test(line) ? "ul" : NUMBERED.test(line) ? "ol" : null;
    if (listTag) {
      const item = listTag === "ul" ? BULLET : NUMBERED;
      const items: string[] = [];
      for (let match = lines[i]?.match(item); match; match = lines[i]?.match(item)) {
        items.push("<li>" + md(match[1]) + "</li>");
        i += 1;
      }
      out.push("<" + listTag + ">" + items.join("") + "</" + listTag + ">");
      continue;
    }

    if (QUOTE.test(line)) {
      const body: string[] = [];
      for (let match = lines[i]?.match(QUOTE); match; match = lines[i]?.match(QUOTE)) {
        body.push(match[1]);
        i += 1;
      }
      out.push("<blockquote>" + renderMarkdown(body.join("\n"), options) + "</blockquote>");
      continue;
    }

    const para: string[] = [];
    while (i < lines.length && lines[i].trim() && !startsBlock(lines[i])) para.push(md(lines[i++]));
    out.push("<p>" + para.join("<br>") + "</p>");
  }

  return out.join("");
}
