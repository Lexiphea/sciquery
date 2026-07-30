// The paper picker, factored out of the graph's seed box: a debounced /papers
// lookup whose hits drop into a `.suggest` list of title + authors · year.
// Every input that names a paper wears it — the graph seed, both claim-trace
// endpoints — so they answer the same way when the lookup is empty or down.
import { api } from "./api.js";
import { authorsLine, debounce, el, esc } from "./dom.js";

export interface PaperSuggestion {
  paper_id: string;
  title?: string | null;
  authors?: string[] | null;
  year?: number | null;
}

export interface TypeaheadOptions {
  input: HTMLInputElement;
  box: HTMLElement;
  onPick: (paper: PaperSuggestion) => void;
  /** Shown in place of hits when the lookup itself fails. */
  unavailable?: string;
}

export function mountPaperTypeahead(opts: TypeaheadOptions): void {
  const { input, box, onPick } = opts;
  const unavailable = opts.unavailable || "search unavailable — is the API up?";
  let token = 0; // discard out-of-order responses
  const close = () => {
    box.hidden = true;
    box.innerHTML = "";
  };
  const search = debounce(async () => {
    const mine = ++token;
    const q = input.value.trim();
    if (!q) {
      close();
      return;
    }
    let papers: PaperSuggestion[];
    try {
      papers = await api<PaperSuggestion[]>("/papers?limit=8&query=" + encodeURIComponent(q));
    } catch {
      // Say so rather than leaving the last query's hits sitting there as if
      // they still answered what was typed.
      if (mine !== token) return;
      box.innerHTML = '<div class="sg-empty mono">' + esc(unavailable) + "</div>";
      box.hidden = false;
      return;
    }
    if (mine !== token) return;
    box.innerHTML = "";
    if (!papers || !papers.length) {
      box.innerHTML = '<div class="sg-empty">No matching papers.</div>';
      box.hidden = false;
      return;
    }
    for (const p of papers) {
      const sub = [authorsLine(p.authors, 1), p.year].filter(Boolean).join(" · ");
      const button = el(
        '<button type="button"><span class="sg-title">' +
          esc(p.title || p.paper_id) +
          "</span>" +
          (sub ? '<span class="sg-sub">' + esc(sub) + "</span>" : "") +
          "</button>",
      );
      button.addEventListener("click", () => {
        close();
        onPick(p);
      });
      box.appendChild(button);
    }
    box.hidden = false;
  }, 220);
  input.addEventListener("input", search);
  // Enter takes the top hit — the one the reader is looking at — instead of
  // leaving a half-typed name with nothing picked.
  input.addEventListener("keydown", (event: KeyboardEvent) => {
    if (event.key !== "Enter" || box.hidden) return;
    event.preventDefault();
    box.querySelector<HTMLButtonElement>("button")?.click();
  });
  document.addEventListener("click", (event: MouseEvent) => {
    if (!box.hidden && event.target instanceof Node && !box.contains(event.target) && event.target !== input) {
      box.hidden = true;
    }
  });
}
