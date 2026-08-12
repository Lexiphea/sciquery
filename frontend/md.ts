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

function mathHtml(value: string): string {
  return value
    .replace(/_\{([^{}]+)\}/g, "<sub>$1</sub>")
    .replace(/\^\{([^{}]+)\}/g, "<sup>$1</sup>")
    .replace(/_([A-Za-z0-9])/g, "<sub>$1</sub>")
    .replace(/\^([A-Za-z0-9])/g, "<sup>$1</sup>");
}

function inline(text: string, validMarker?: MarkerValidator): string {
  const math: string[] = [];
  let out = esc(text).replace(/\\\((.+?)\\\)|\$([^$\n]+)\$/g, (_match, paren: string, dollar: string) => {
    const token = `@@SCIQUERY_MATH_${math.length}@@`;
    math.push('<span class="math">' + mathHtml(paren || dollar) + "</span>");
    return token;
  });
  out = out.replace(/`([^`]+)`/g, "<code>$1</code>");
  out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  out = out.replace(/(^|[\s(])\*([^*\s][^*]*)\*/g, "$1<em>$2</em>");
  out = out.replace(/\[S(\d+)\]/g, (_match: string, n: string) => {
    const marker = "S" + n;
    const valid = !validMarker || validMarker(marker);
    if (!valid) return '<span class="cite invalid" title="Unresolved citation">[' + marker + "]</span>";
    return '<button type="button" class="cite" data-marker="' + marker + '">[' + marker + "]</button>";
  });
  return out.replace(/@@SCIQUERY_MATH_(\d+)@@/g, (_match, index: string) => math[Number(index)] || "");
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
