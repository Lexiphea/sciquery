import DOMPurify from "dompurify";
import katex from "katex";
import "katex/dist/katex.min.css";
import { marked } from "marked";

import { esc } from "./dom.js";

type MarkerValidator = (marker: string) => boolean;

marked.setOptions({ gfm: true, breaks: true });

function protectMath(text: string): { text: string; math: string[] } {
  const math: string[] = [];
  const protect = (_match: string, display: string, paren: string, bracket: string, dollar: string): string => {
    const source = display || paren || bracket || dollar;
    const token = `SCIQUERYMATH${math.length}TOKEN`;
    try {
      math.push(katex.renderToString(source, { displayMode: !!(display || bracket), throwOnError: false }));
    } catch {
      math.push(esc(source));
    }
    return token;
  };
  return {
    text: text.replace(/\$\$([\s\S]+?)\$\$|\\\((.+?)\\\)|\\\[([\s\S]+?)\\\]|\$([^$\n]+)\$/g, protect),
    math,
  };
}

export function renderMarkdown(
  text: string | null | undefined,
  options: { validMarker?: MarkerValidator } = {},
): string {
  const source = String(text || "");
  if (!source.trim()) return "";
  const { text: protectedText, math } = protectMath(source);
  const rendered = marked.parse(protectedText, { async: false }) as string;
  const clean = DOMPurify.sanitize(rendered, { USE_PROFILES: { html: true } });
  const withCitations = clean.replace(/\[S(\d+)\]/g, (_match: string, n: string) => {
    const marker = `S${n}`;
    if (options.validMarker && !options.validMarker(marker))
      return `<span class="cite invalid" title="Unresolved citation">[${marker}]</span>`;
    return `<button type="button" class="cite" data-marker="${marker}">[${marker}]</button>`;
  });
  return withCitations.replace(/SCIQUERYMATH(\d+)TOKEN/g, (_match, index: string) => math[Number(index)] || "");
}
