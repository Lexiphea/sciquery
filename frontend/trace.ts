// Claim tracing — how a claim travels from one paper to another through the
// citation graph, hop by hop. Citation edges only, so the chain is provenance
// rather than resemblance, and each hop's centrepiece is the sentence that
// actually did the citing. The chain is honest about two things the graph
// cannot show: which way each citation really points (a chain may run against
// the walk), and hops where the edge is known but no sentence was ever
// extracted.
//
// The module owns the trace bar in the graph toolbar and the chain rail; it
// reaches the graph itself only through the injected TraceHost, so the canvas
// stays graph.ts's business.
import { api } from "./api.js";
import { $, busyLine, el, esc } from "./dom.js";
import { openPaperDrawer } from "./drawer.js";
import { mountPaperTypeahead } from "./typeahead.js";

interface TracePaper {
  paper_id: string;
  title?: string | null;
  year?: number | null;
}
interface TraceHop {
  citing: TracePaper;
  cited: TracePaper;
  direction: "forward" | "reverse";
  citation_id?: string | null;
  context_sentence?: string | null;
  section_name?: string | null;
  intent?: string | null;
  resolution_confidence?: number | null;
  other_citations?: number;
}
interface ClaimPath {
  from_paper_id: string;
  to_paper_id: string;
  reachable: boolean;
  direction?: "forward" | "reverse" | "mixed" | null;
  hop_count: number;
  max_hops: number;
  path: string[];
  hops: TraceHop[];
}
export interface Endpoint {
  id: string;
  title: string;
}
export interface TraceHost {
  /**
   * Light up the chain on the canvas; null clears it. The canvas holds a slice
   * of the corpus, so it answers with how many of the chain's papers it could
   * actually show — see chainVisibilityChanged for the same news later on.
   */
  highlightPath(ids: string[] | null): number;
  /** The chain rail opened or closed — the stage changed width. */
  railChanged(open: boolean): void;
  /** The rail shows one thing at a time. */
  closeDetail(): void;
  /** Bring a chain paper up on the canvas. */
  reveal(paperId: string, title?: string | null): void;
}

const NO_HOST: TraceHost = {
  highlightPath: () => 0,
  railChanged: () => {},
  closeDetail: () => {},
  reveal: () => {},
};
let host: TraceHost = NO_HOST;

// Intent tone, matching the drawer's citation chips: only the two adversarial
// labels are painted, so the colour keeps meaning something. (drawer.ts holds
// the same map privately; the vocabulary is shared, not the module.)
const INTENT_TONE: Record<string, string> = { contradiction: "bad", limitation: "warn" };
const HOP_CHOICES = [3, 6, 10];
const DEFAULT_HOPS = 6;

const T = {
  from: null as Endpoint | null,
  to: null as Endpoint | null,
  maxHops: DEFAULT_HOPS,
  token: 0, // monotonic; stale /graph/path responses are discarded
  chain: 0, // papers in the chain the rail is showing — the denominator below
};

// =====================================================================
// The trace bar
// =====================================================================
function bar() {
  return $("graph-trace-bar");
}
function runButton() {
  return $<HTMLButtonElement>("trace-run");
}
function inputFor(which: "from" | "to") {
  return $<HTMLInputElement>("trace-" + which + "-input");
}
function suggestFor(which: "from" | "to") {
  return $("trace-" + which + "-suggest");
}

export function openBar(focus?: "from" | "to"): void {
  bar().hidden = false;
  $("graph-trace-toggle").setAttribute("aria-expanded", "true");
  if (focus) inputFor(focus).focus();
}
/** Esc / the toggle: put the bar away, keeping the endpoints it holds. */
export function closeBar(): boolean {
  if (bar().hidden) return false;
  bar().hidden = true;
  $("graph-trace-toggle").setAttribute("aria-expanded", "false");
  for (const which of ["from", "to"] as const) suggestFor(which).hidden = true;
  return true;
}

export function setEndpoint(which: "from" | "to", endpoint: Endpoint | null): void {
  T[which] = endpoint;
  inputFor(which).value = endpoint ? endpoint.title : "";
  syncRun();
}

// The action is only meaningful with two distinct papers, and says which of the
// two it is still waiting for.
function syncRun(): void {
  const button = runButton();
  const same = !!T.from && !!T.to && T.from.id === T.to.id;
  button.disabled = !T.from || !T.to || same;
  button.title = !T.from
    ? "Pick the paper to trace from"
    : !T.to
      ? "Pick the paper to trace to"
      : same
        ? "Pick two different papers"
        : "";
}

// =====================================================================
// The chain rail
// =====================================================================
function panel() {
  return $("graph-trace-panel");
}
function openPanel(): void {
  const node = panel();
  if (!node.hidden) return;
  host.closeDetail(); // the rail shows one thing at a time
  node.hidden = false;
  $("view-graph").classList.add("trace-open");
  host.railChanged(true);
}
export function closePanel(): boolean {
  const node = panel();
  if (node.hidden) return false;
  T.token++; // abandon an in-flight trace rather than fill a closed rail
  T.chain = 0;
  node.hidden = true;
  node.innerHTML = "";
  $("view-graph").classList.remove("trace-open");
  host.highlightPath(null);
  host.railChanged(false);
  return true;
}
/** Esc / the detail panel taking the rail: close whatever trace has open. */
export function closeTraceSuggest(): boolean {
  for (const which of ["from", "to"] as const) {
    const box = suggestFor(which);
    if (!box.hidden) {
      box.hidden = true;
      return true;
    }
  }
  return false;
}

// One shell per render: heading, the endpoints it answered for, and a body the
// caller fills with the chain, the empty state or the failure.
function panelBody(sub: string): HTMLElement {
  const node = panel();
  node.innerHTML =
    '<div class="trace-head"><div class="trace-top">' +
    '<h2 class="trace-title">Claim chain</h2>' +
    '<button type="button" class="tool-btn trace-close">Close</button></div>' +
    '<div class="trace-sub">' +
    sub +
    "</div></div>" +
    '<div class="trace-body"></div>';
  node.querySelector<HTMLElement>(".trace-close")!.addEventListener("click", () => {
    closePanel();
  });
  return node.querySelector<HTMLElement>(".trace-body")!;
}
function endpointLine(): string {
  const from = T.from ? T.from.title : "";
  const to = T.to ? T.to.title : "";
  return esc(from) + ' <span class="ts-arrow" aria-hidden="true">→</span> ' + esc(to);
}

/**
 * How much of the chain the canvas is actually showing. The chain is
 * corpus-wide while the graph holds a slice, so the highlight is usually
 * partial — state which part, in the rail's own quiet register, and state
 * nothing at all when the whole chain is on screen. The graph calls this again
 * whenever the slice moves under the chain.
 */
export function chainVisibilityChanged(shown: number): void {
  const sub = panel().querySelector<HTMLElement>(".trace-sub");
  if (!sub) return; // no chain rendered (closed, busy, unreachable, failed)
  sub.querySelector(".trace-visible")?.remove();
  if (!T.chain || shown >= T.chain) return;
  sub.appendChild(
    el(
      '<div class="ts-count trace-visible">' +
        (shown === 0
          ? "None of the chain's " + T.chain + " papers are in the current graph view."
          : shown + " of " + T.chain + " chain papers are in the current graph view.") +
        "</div>",
    ),
  );
}

// =====================================================================
// Running
// =====================================================================
export async function run(): Promise<void> {
  const from = T.from;
  const to = T.to;
  if (!from || !to || from.id === to.id) return;
  const mine = ++T.token;
  T.chain = 0;
  openPanel();
  host.highlightPath(null);
  const body = panelBody(endpointLine());
  body.innerHTML = busyLine("tracing the citation path…");
  panel().setAttribute("aria-busy", "true");
  let data: ClaimPath;
  try {
    data = await api<ClaimPath>(
      "/graph/path?from=" + encodeURIComponent(from.id) + "&to=" + encodeURIComponent(to.id) + "&max_hops=" + T.maxHops,
    );
  } catch (error: unknown) {
    if (mine !== T.token) return;
    panel().removeAttribute("aria-busy");
    renderError(error);
    return;
  }
  if (mine !== T.token) return;
  panel().removeAttribute("aria-busy");
  if (!data.reachable || !data.path.length) {
    renderUnreachable(data);
    return;
  }
  T.chain = data.path.length;
  renderChain(data);
  chainVisibilityChanged(host.highlightPath(data.path));
}

function renderError(error: unknown): void {
  const body = panelBody(endpointLine());
  const detail = error instanceof Error ? error.message : String(error);
  body.innerHTML = '<div class="error-state"><strong>Could not trace a path.</strong>' + esc(detail) + "</div>";
}

// reachable: false is an answer, not a failure — so it reads as a quiet note
// with the one control that could change it.
function renderUnreachable(data: ClaimPath): void {
  const body = panelBody(endpointLine());
  body.appendChild(
    el(
      '<div class="state-quiet">No citation path connects these papers within ' +
        data.max_hops +
        " hop" +
        (data.max_hops === 1 ? "" : "s") +
        ".</div>",
    ),
  );
  body.appendChild(hopsControl());
}
function hopsControl(): HTMLElement {
  const wrap = el(
    '<div class="trace-deeper"><label>Search deeper<select class="trace-hops" aria-label="Maximum hops">' +
      HOP_CHOICES.map(
        (n) => '<option value="' + n + '"' + (n === T.maxHops ? " selected" : "") + ">" + n + " hops</option>",
      ).join("") +
      "</select></label></div>",
  );
  wrap.querySelector<HTMLSelectElement>("select")!.addEventListener("change", function () {
    T.maxHops = parseInt(this.value, 10) || DEFAULT_HOPS;
    void run();
  });
  return wrap;
}

// =====================================================================
// The chain
// =====================================================================
function renderChain(data: ClaimPath): void {
  const hops = data.hop_count || data.hops.length;
  const shape = data.direction === "mixed" ? "both directions" : data.direction === "reverse" ? "cited by" : "cites";
  const body = panelBody(
    endpointLine() +
      '<div class="ts-count mono">' +
      hops +
      " hop" +
      (hops === 1 ? "" : "s") +
      " · " +
      esc(shape) +
      "</div>",
  );
  // Titles and years arrive on the hops, not on `path` — index them once.
  const meta = new Map<string, TracePaper>();
  for (const hop of data.hops) {
    meta.set(hop.citing.paper_id, hop.citing);
    meta.set(hop.cited.paper_id, hop.cited);
  }
  const list = el('<ol class="chain"></ol>');
  data.path.forEach((paperId, at) => {
    const role = at === 0 ? "from" : at === data.path.length - 1 ? "to" : null;
    list.appendChild(nodeItem(meta.get(paperId) || { paper_id: paperId }, role));
    const hop = data.hops[at];
    if (hop) list.appendChild(hopItem(hop));
  });
  body.appendChild(list);
}

function nodeItem(paper: TracePaper, role: "from" | "to" | null): HTMLElement {
  const item = el('<li class="chain-node' + (role ? " " + role : "") + '"></li>');
  const card = el('<div class="cn-card"></div>');
  if (role) card.appendChild(el('<span class="cn-role mono">' + role + "</span>"));
  const title = el<HTMLButtonElement>(
    '<button type="button" class="cn-title">' + esc(paper.title || paper.paper_id) + "</button>",
  );
  title.addEventListener("click", () => host.reveal(paper.paper_id, paper.title));
  card.appendChild(title);
  if (paper.year) card.appendChild(el('<span class="cn-year mono">' + esc(paper.year) + "</span>"));
  item.appendChild(card);
  return item;
}

function hopItem(hop: TraceHop): HTMLElement {
  // `direction` is about the walk, not the citation: forward means the citation
  // runs down the chain, reverse means it points back up it.
  const reverse = hop.direction === "reverse";
  const item = el('<li class="chain-hop"></li>');
  const block = el('<div class="hop ' + (reverse ? "reverse" : "forward") + '"></div>');
  block.appendChild(
    el(
      '<div class="hop-dir"><span class="hop-arrow" aria-hidden="true">' +
        (reverse ? "↑" : "↓") +
        '</span><span class="hop-rel">' +
        (reverse ? "is cited by" : "cites") +
        "</span></div>",
    ),
  );
  const quote = (hop.context_sentence || "").trim();
  if (quote) {
    block.appendChild(el('<blockquote class="hop-quote">' + esc(quote) + "</blockquote>"));
    block.appendChild(
      el('<div class="hop-attr">quoted from ' + esc(hop.citing.title || hop.citing.paper_id) + "</div>"),
    );
  } else {
    // The edge is real; only the sentence is missing. Say which, quietly.
    block.appendChild(el('<p class="hop-void">The citation exists, but no sentence was extracted for it.</p>'));
  }
  const meta = el('<div class="hop-meta"></div>');
  if (hop.section_name) meta.appendChild(el('<span class="hop-sec">' + esc(hop.section_name) + "</span>"));
  const intent = (hop.intent || "").trim();
  if (intent) {
    const tone = INTENT_TONE[intent];
    meta.appendChild(el('<span class="tag intent' + (tone ? " " + tone : "") + '">' + esc(intent) + "</span>"));
  }
  if (typeof hop.resolution_confidence === "number") {
    meta.appendChild(
      el('<span class="hop-conf mono">match ' + Math.round(hop.resolution_confidence * 100) + "%</span>"),
    );
  }
  if (meta.children.length) block.appendChild(meta);
  const others = hop.other_citations || 0;
  if (others > 0) {
    const more = el<HTMLButtonElement>(
      '<button type="button" class="hop-more">+' + others + " more citation" + (others === 1 ? "" : "s") + "</button>",
    );
    more.title = "Open the citing paper's full citation record";
    more.addEventListener("click", () => openPaperDrawer(hop.citing.paper_id));
    block.appendChild(more);
  }
  item.appendChild(block);
  return item;
}

// =====================================================================
export function init(traceHost: TraceHost): void {
  host = traceHost;
  $("graph-trace-toggle").addEventListener("click", () => {
    if (bar().hidden) openBar(T.from ? "to" : "from");
    else {
      closeBar();
      closePanel();
    }
  });
  for (const which of ["from", "to"] as const) {
    mountPaperTypeahead({
      input: inputFor(which),
      box: suggestFor(which),
      unavailable: "paper lookup unavailable — is the API up?",
      onPick: (paper) => {
        setEndpoint(which, { id: paper.paper_id, title: paper.title || paper.paper_id });
        // Two endpoints and the reader has said everything the trace needs.
        if (T.from && T.to && T.from.id !== T.to.id) void run();
      },
    });
    // Typing over a picked endpoint retires it — the input must never show one
    // paper while the trace holds another.
    inputFor(which).addEventListener("input", () => {
      const current = T[which];
      if (current && inputFor(which).value !== current.title) {
        T[which] = null;
        syncRun();
      }
    });
  }
  runButton().addEventListener("click", () => {
    void run();
  });
  syncRun();
}

/**
 * The detail panel's entry point. Picks the endpoint the reader has not named
 * yet — the destination when a start is already set (or a seed can be it), the
 * start otherwise — and traces as soon as both ends are known.
 */
export function traceAction(paper: Endpoint, seed: Endpoint | null): { label: string; run: () => void } {
  if (T.from && T.from.id !== paper.id) {
    return {
      label: "Trace to here",
      run: () => {
        openBar();
        setEndpoint("to", paper);
        void run();
      },
    };
  }
  if (seed && seed.id !== paper.id) {
    return {
      label: "Trace from seed",
      run: () => {
        openBar();
        setEndpoint("from", seed);
        setEndpoint("to", paper);
        void run();
      },
    };
  }
  return {
    label: "Trace from here",
    run: () => {
      setEndpoint("from", paper);
      setEndpoint("to", null);
      openBar("to");
    },
  };
}
