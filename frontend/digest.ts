// arXiv digest — a review queue, not a feed. Each row is a recent arXiv paper
// that sits close to the corpus and is waiting for a verdict: Accept ingests it
// through the normal arXiv path, Dismiss retires it for good. Nothing here adds
// a paper on its own, and the panel says so.
//
// The panel wears the drawer's chrome (same slide-in, same shared scrim) because
// it is the same kind of surface: one thing at a time, over the whole app.

import { api } from "./api.js";
import { emit } from "./bus.js";
import { $, authorsLine, busyLine, el, esc, scrim, showElapsed, statusLine, toast } from "./dom.js";

interface DigestItem {
  id: string;
  arxiv_id: string;
  title: string;
  authors: string[];
  year?: number | null;
  abstract?: string | null;
  categories: string[];
  score?: number | null;
  status: "pending" | "accepted" | "dismissed";
  paper_id?: string | null;
}
interface DigestList {
  items: DigestItem[];
  counts: Record<string, number>;
}
interface DigestFetch {
  categories: string[];
  fetched: number;
  added: number;
  skipped_in_corpus: number;
  skipped_seen: number;
}

// The queue is capped server-side too; asking for more would only invite a
// scroll where a fetch is the better move.
const PAGE = 50;
let open = false;
let loadToken = 0;
let lastFocus: HTMLElement | null = null;

function panel() {
  return $("digest-panel");
}
function list() {
  return $("digest-list");
}

// =====================================================================
// Opening and closing
// =====================================================================
export function openPanel(): void {
  if (open) return;
  open = true;
  lastFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
  const node = panel();
  node.hidden = false;
  scrim.push(closePanel);
  node.classList.add("show");
  $("digest-open").setAttribute("aria-expanded", "true");
  $<HTMLButtonElement>("digest-close").focus();
  void load();
}

export function closePanel(): boolean {
  if (!open) return false;
  open = false;
  loadToken++; // a reply arriving after the close must not fill a closed panel
  const node = panel();
  node.classList.remove("show");
  scrim.pop();
  setTimeout(() => {
    if (!open) node.hidden = true;
  }, 200);
  $("digest-open").setAttribute("aria-expanded", "false");
  lastFocus?.focus();
  return true;
}

// =====================================================================
// Loading the queue
// =====================================================================
async function load(): Promise<void> {
  const mine = ++loadToken;
  list().innerHTML = busyLine("reading the review queue…");
  let data: DigestList;
  try {
    data = await api<DigestList>("/digest?status=pending&limit=" + PAGE);
  } catch (error: unknown) {
    if (mine !== loadToken) return;
    list().innerHTML =
      '<div class="error-state"><strong>Could not load the digest.</strong>' +
      esc(error instanceof Error ? error.message : String(error)) +
      "</div>";
    return;
  }
  if (mine !== loadToken) return;
  render(data);
}

function render(data: DigestList): void {
  const body = list();
  body.replaceChildren();
  setBadge(data.counts.pending || 0);
  if (!data.items.length) {
    body.appendChild(emptyState());
    return;
  }
  const rows = el('<div class="dg-list"></div>');
  for (const item of data.items) rows.appendChild(row(item));
  body.appendChild(rows);
}

// Honest about the two different nothings: an empty queue is not a broken one.
function emptyState(): HTMLElement {
  return el(
    '<div class="dg-empty"><span class="big">Nothing pending</span>' +
      "<p>Fetch to check arXiv for papers near your corpus.</p></div>",
  );
}

function setBadge(pending: number): void {
  const badge = $("digest-badge");
  badge.textContent = pending ? String(pending) : "";
  badge.hidden = pending === 0;
}

// =====================================================================
// One candidate
// =====================================================================
function row(item: DigestItem): HTMLElement {
  const node = el('<article class="dg-row"></article>');
  node.dataset.id = item.id;
  // A queue read back after a reload can already hold verdicts; an accepted one
  // arrives settled rather than offering the decision a second time.
  if (item.status === "accepted") node.classList.add("accepted");
  node.appendChild(
    el(
      '<a class="dg-title" href="https://arxiv.org/abs/' +
        esc(item.arxiv_id) +
        '" target="_blank" rel="noopener noreferrer">' +
        esc(item.title) +
        "</a>",
    ),
  );
  const who = authorsLine(item.authors, 3);
  const sub = [who, item.year ? String(item.year) : ""].filter(Boolean).join(" · ");
  if (sub) node.appendChild(el('<div class="dg-sub">' + esc(sub) + "</div>"));
  node.appendChild(meter(item.score));
  const abstract = (item.abstract || "").trim();
  if (abstract) {
    node.appendChild(
      el('<details class="dg-abstract"><summary>Abstract</summary><p>' + esc(abstract) + "</p></details>"),
    );
  }
  node.appendChild(item.status === "accepted" ? added(item.paper_id) : verdicts(item));
  return node;
}

// The retrieval bars' grammar, one row of it: a label, a quiet fill, a number.
// An unscored candidate says so rather than showing an empty bar.
function meter(score: number | null | undefined): HTMLElement {
  if (typeof score !== "number") {
    return el('<div class="dg-meter unscored mono">closeness unknown — the corpus has no index yet</div>');
  }
  const width = Math.max(0, Math.min(1, score)) * 100;
  return el(
    '<div class="dg-meter"><span class="dg-meter-lbl">near corpus</span>' +
      '<span class="dg-bar"><span class="dg-fill" style="width:' +
      width.toFixed(1) +
      '%"></span></span>' +
      '<span class="dg-val mono">' +
      score.toFixed(3) +
      "</span></div>",
  );
}

function verdicts(item: DigestItem): HTMLElement {
  const wrap = el('<div class="dg-actions"></div>');
  const accept = el<HTMLButtonElement>('<button type="button" class="btn primary dg-accept">Accept</button>');
  const dismiss = el<HTMLButtonElement>('<button type="button" class="btn ghost dg-dismiss">Dismiss</button>');
  accept.addEventListener("click", () => {
    void decide(item, "accept", accept, dismiss);
  });
  dismiss.addEventListener("click", () => {
    void decide(item, "dismiss", dismiss, accept);
  });
  wrap.appendChild(accept);
  wrap.appendChild(dismiss);
  return wrap;
}

// The settled state of an accepted row. Ingestion gives back a paper id, so the
// note can also be a way in: the panel steps aside and the reader takes over.
function added(paperId: string | null | undefined): HTMLElement {
  const note = el('<div class="dg-added"><span>added to library</span></div>');
  if (!paperId) return note;
  const open = el<HTMLButtonElement>('<button type="button" class="dg-open">open in reader</button>');
  open.addEventListener("click", () => {
    closePanel();
    emit("open-reader", paperId);
  });
  note.appendChild(open);
  return note;
}

// Accepting runs a real ingestion (metadata, PDF, parse, index), so the button
// carries the busy idiom and both verdicts lock while it does.
async function decide(
  item: DigestItem,
  verdict: "accept" | "dismiss",
  pressed: HTMLButtonElement,
  other: HTMLButtonElement,
): Promise<void> {
  if (pressed.disabled) return;
  const label = pressed.textContent || "";
  pressed.disabled = true;
  other.disabled = true;
  const stopTimer = verdict === "accept" ? showElapsed(pressed, "Downloading and indexing") : null;
  if (verdict === "accept") pressed.classList.add("busy");
  let decided: DigestItem;
  try {
    decided = await api<DigestItem>("/digest/" + encodeURIComponent(item.id) + "/" + verdict, { method: "POST" });
  } catch (error: unknown) {
    stopTimer?.();
    pressed.classList.remove("busy");
    pressed.textContent = label;
    pressed.disabled = false;
    other.disabled = false;
    statusLine($("digest-status"), error instanceof Error ? error.message : String(error), "error");
    return;
  }
  stopTimer?.();
  settle(item, verdict, decided.paper_id);
  if (verdict === "accept") {
    statusLine($("digest-status"), "Added to your library.", "success");
    emit("library-changed", decided.paper_id ?? null);
  }
}

// A decided row does not vanish mid-review: accepted rows keep their place with
// a quiet note, dismissed ones step out and let the queue close up.
function settle(item: DigestItem, verdict: "accept" | "dismiss", paperId?: string | null): void {
  const node = list().querySelector<HTMLElement>('.dg-row[data-id="' + item.id + '"]');
  if (!node) return;
  if (verdict === "accept") {
    node.classList.add("accepted");
    node.querySelector(".dg-actions")?.replaceWith(added(paperId));
  } else {
    node.remove();
    toast("Dismissed — later fetches will skip it.");
  }
  const remaining = list().querySelectorAll(".dg-row:not(.accepted)").length;
  setBadge(remaining);
  if (!list().querySelector(".dg-row")) list().replaceChildren(emptyState());
}

// =====================================================================
// Fetching
// =====================================================================
async function fetchNow(): Promise<void> {
  const button = $<HTMLButtonElement>("digest-fetch");
  if (button.disabled) return;
  button.disabled = true;
  button.classList.add("busy");
  const label = button.textContent || "Fetch now";
  button.textContent = "Checking arXiv…";
  statusLine($("digest-status"), "");
  try {
    const result = await api<DigestFetch>("/digest/fetch", { method: "POST" });
    $("digest-scope").textContent = result.categories.length ? result.categories.join(" · ") : "";
    statusLine($("digest-status"), fetchSummary(result), result.added ? "success" : undefined);
    await load();
  } catch (error: unknown) {
    statusLine($("digest-status"), error instanceof Error ? error.message : String(error), "error");
  } finally {
    button.classList.remove("busy");
    button.textContent = label;
    button.disabled = false;
  }
}

// The skips are the interesting part of a fetch: they say why a 50-paper listing
// produced three candidates.
function fetchSummary(result: DigestFetch): string {
  if (!result.categories.length) {
    return "No arXiv categories in the corpus yet — add an arXiv paper first.";
  }
  const parts = [result.added + (result.added === 1 ? " new candidate" : " new candidates")];
  if (result.skipped_in_corpus) parts.push(result.skipped_in_corpus + " already in your library");
  if (result.skipped_seen) parts.push(result.skipped_seen + " already reviewed");
  return parts.join(" · ");
}

// =====================================================================
export function init(): void {
  $("digest-open").addEventListener("click", () => {
    if (open) closePanel();
    else openPanel();
  });
  $("digest-close").addEventListener("click", () => {
    closePanel();
  });
  $("digest-fetch").addEventListener("click", () => {
    void fetchNow();
  });
}
