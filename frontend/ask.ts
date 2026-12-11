// Ask — three ways to put a question to the whole corpus, chosen with the mode
// segmented control at the top of the view.
//
//   Chat    a persistent, streaming conversation across every paper (the shared
//           chat panel, scoped corpus-wide instead of to one paper)
//   Report  grounded synthesis: an async job with polling and cancel (sync
//           fallback for older servers), a worklog with staged progress, and an
//           honest "no grounded answer" state instead of a dressed-up refusal
//   Search  ranked passages, with the retrieval channels behind each hit
//
// Report and Search are independent flows with their own busy state and result
// region. Chat has its own surface and never touches either region.
import { ApiError, api, sseStream } from "./api.js";
import { emit } from "./bus.js";
import { ChatPanel } from "./chatpanel.js";
import {
  $,
  authorsLine,
  busyLine,
  confirmDialog,
  debounce,
  el,
  esc,
  fmtMs,
  fmtScore,
  metaLine,
  num,
  statusLine,
} from "./dom.js";
import { openPaperDrawer } from "./drawer.js";
import { renderMarkdown } from "./md.js";
import type { Metadata, UploadResult } from "./types.js";
import { wireDropzone } from "./upload.js";
import { Worklog } from "./worklog.js";

interface AskControls {
  query: string;
  mode: string;
  retrievalMode: string;
  topK: number;
  yearMin: number | null;
  yearMax: number | null;
  venue: string;
  maxHops: number;
  format: string;
}
interface AskBody {
  query: string;
  retrieval_mode: string;
  top_k: number;
  year_min?: number;
  year_max?: number;
  venue?: string;
  max_hops?: number;
  output_format?: string;
  expand_citations?: boolean;
  include_citation_contexts?: boolean;
  mode?: string;
  max_results?: number;
  paper_id?: string;
}
interface RetrievalDetail {
  score_breakdown?: Record<string, number> | null;
  explanation?: string | null;
  section?: string | null;
  page_start?: number | null;
  page_end?: number | null;
}
interface Source extends Metadata, RetrievalDetail {
  paper_id: string;
  title?: string | null;
  retrieval_score?: number | null;
  citation_context?: string | null;
}
interface Claim {
  claim: string;
  support_status?: string | null;
  source_ids?: string[] | null;
}
interface RetrievalDebug {
  retrieval_ms?: number;
  synthesis_ms?: number;
  retrieved_count?: number;
  mode?: string | null;
}
interface SynthesisResult {
  answer?: string | null;
  verification_status?: string | null;
  sources?: Source[] | null;
  claims?: Claim[] | null;
  retrieval_debug?: RetrievalDebug | null;
  hallucination_rate?: number | null;
}
interface CreatedJob {
  job_id?: string | null;
}
interface IngestCreatedJob {
  job_id: string;
}
interface SynthesisJob {
  status: string;
  result?: SynthesisResult | null;
  error?: string | null;
  failure_code?: string | null;
}
interface SearchResult extends RetrievalDetail {
  paper_id: string;
  score?: number | null;
  text?: string | null;
}
interface SearchDiagnostics {
  degradations?: string[] | null;
}
interface SearchResponse {
  results?: SearchResult[] | null;
  mode?: string | null;
  operating_mode?: string | null;
  diagnostics?: SearchDiagnostics | null;
}
interface PaperMetadata extends Metadata {
  title?: string | null;
}
interface PaperHit extends Metadata {
  paper_id: string;
  title?: string | null;
}
interface IngestJob {
  status: string;
  papers_discovered?: number | null;
  papers_processed?: number | null;
  papers_failed?: number | null;
  error_log?: string[] | null;
}
interface ExpandPreview {
  arxiv_candidate_count?: number | null;
  candidate_count?: number | null;
}
interface ExpandRun {
  job_id?: string | null;
  detail?: string | null;
}

const VERIFY: Record<string, string> = { verified: "verified", partial: "partially supported", failed: "unsupported" };
const CLAIM_STATUS: Record<string, string> = {
  direct: "supported",
  cited_unverified: "cited · unverified",
  unsupported: "unsupported",
};
// Staged progress, inferred from elapsed time while the job polls.
const STAGES: ReadonlyArray<readonly [number, string]> = [
  [0, "retrieving candidate passages"],
  [4, "weighing the evidence"],
  [11, "drafting the synthesis"],
  [24, "verifying claims against sources"],
];
// Retrieval degradations the server reports on `diagnostics.degradations`.
// Unknown codes are shown verbatim rather than swallowed.
const DEGRADATIONS: Record<string, string> = {
  reranker_unavailable: "reranker unavailable — results are fusion-only",
  reranker_disabled: "reranker off for this depth — results are fusion-only",
  rerank_cap_exceeded: "too many candidates to rerank — the tail keeps its fusion order",
  sparse_unavailable: "keyword index unavailable — results are dense-only",
  graph_unavailable: "citation graph unavailable — no graph expansion",
  graph_bridge_skipped_deadline: "graph expansion cut short by the time budget",
  filtered_results_incomplete: "filters trimmed the pool — fewer results than asked for",
};
// One in-flight promise per paper, shared by every row asking for it.
const metaCache = new Map<string, Promise<PaperMetadata | null>>();
let askRunning = false;
let searchRunning = false;
let askCancel: (() => void) | null = null;
let searchAbort: AbortController | null = null;
// Synthesis runs are generation-scoped so a cancelled run cannot render a late
// response over a newer one.
let askRun = 0;
const growTimers = new Map<string, ReturnType<typeof setTimeout>>();

// =====================================================================
// Modes
// =====================================================================
type AskMode = "chat" | "report" | "search";
const MODE_LEDE: Record<AskMode, string> = {
  chat: "A conversation across the whole corpus — it searches as it goes, and every claim carries the paper it came from.",
  report: "A grounded synthesis across the corpus — every claim traced to a source, or an honest account of why not.",
  search: "The corpus ranked passage by passage, each hit showing the retrieval channels that found it.",
};
const MODE_KEY = "sciquery.ask.mode";
const ACTIVE_ASK_KEY = "sciquery.ask.active";
const ASK_MONITOR_TIMEOUT_MS = 5 * 60 * 1000;
interface ActiveAsk {
  jobId: string;
  controls: AskControls;
  startedAt: number;
}
// Chat mode has two scopes: the whole corpus, and a comparison pinned to the
// 2-3 papers the reader chose. Each keeps its own transcript, so leaving a
// comparison gives the corpus conversation back untouched.
const CORPUS = "corpus";
const COMPARE = "compare";
let askMode: AskMode = "chat";
let chatScope: string = CORPUS;

// =====================================================================
// Comparison scope
// =====================================================================
interface PaperPick {
  id: string;
  title: string;
}
// "off" — corpus only. "picking" — the bar is open, choosing papers. "active" —
// a comparison conversation is on screen.
type CompareState = "off" | "picking" | "active";
const COMPARE_MAX = 3;
let compareState: CompareState = "off";
// The chips in the bar. While a comparison is active these are its papers.
let comparePick: PaperPick[] = [];
let compareActive: PaperPick[] | null = null;
let compareNote = "";

function compareLabel(papers: PaperPick[]): string {
  return papers.map((paper) => paper.title).join(" vs ");
}

const corpusChat = new ChatPanel({
  ids: {
    log: "ask-chat-log",
    form: "ask-chat-form",
    input: "ask-chat-input",
    send: "ask-chat-send",
    clear: "ask-chat-clear",
    history: "ask-chat-history",
    historyMenu: "ask-chat-history-menu",
    historyWrap: "ask-chat-history-wrap",
  },
  emptyHtml: (key) =>
    key === COMPARE && compareActive
      ? "Comparing " +
        esc(compareLabel(compareActive)) +
        '.<span class="hint">Ask how their methods, data or conclusions differ — answers stay inside these papers.</span>'
      : 'A conversation across every paper in the corpus.<span class="hint">Ask what the literature agrees on, where it splits, what is missing…</span>',
  // A corpus conversation is exactly a conversation with no paper.
  paperIdFor: () => null,
  // A comparison declares its papers instead; the server pins the scope to them.
  paperIdsFor: (key) => (key === COMPARE && compareActive ? compareActive.map((paper) => paper.id) : null),
  // "New" in a comparison has nowhere to go but back to the corpus.
  onNew: (key) => {
    if (key !== COMPARE) return false;
    leaveComparison(false);
    return true;
  },
  // The stateless {paper_id, messages[]} shape has no corpus form: without a
  // stored conversation there is nothing to ask.
  statelessFallback: false,
  localToolLabel: "searching a paper for ",
  // Nothing is on screen to jump into here, so every citation is a cross-paper
  // link — blue chip, opens the paper.
  isLocal: () => false,
  openCitation: (cit) => {
    if (cit.paper_id) openPaperDrawer(cit.paper_id);
  },
  openPassage: (cit) => {
    if (cit.paper_id) openPaperDrawer(cit.paper_id);
  },
  openPaper: (paperId) => emit("open-reader", paperId),
});

// The bar is the whole of the comparison's state on screen: which papers, and
// whether they are still being chosen.
function renderCompareBar(): void {
  $("ask-compare-bar").hidden = compareState === "off";
  $("ask-compare-toggle").hidden = compareState !== "off";
  const chips = $("ask-compare-chips");
  chips.innerHTML = "";
  for (const paper of comparePick) {
    const chip = el(
      '<span class="filter-chip"><span class="fc-text">' +
        esc(paper.title) +
        '</span><button type="button" class="fc-x" aria-label="Remove ' +
        esc(paper.title) +
        ' from the comparison">×</button></span>',
    );
    chip.querySelector<HTMLButtonElement>(".fc-x")?.addEventListener("click", () => {
      dropComparePaper(paper.id);
    });
    chips.appendChild(chip);
  }
  const picking = compareState === "picking";
  $("ask-compare-pick").hidden = !picking || comparePick.length >= COMPARE_MAX;
  $("ask-compare-start").hidden = !picking;
  $<HTMLButtonElement>("ask-compare-start").disabled = comparePick.length < 2;
  $("ask-compare-cancel").textContent = picking ? "Cancel" : "Leave comparison";
  $("ask-compare-note").textContent = compareHint();
}
// The bar's one line of guidance: why a comparison could not start, or how many
// more papers it wants. An active comparison needs neither.
function compareHint(): string {
  if (compareNote) return compareNote;
  if (compareState !== "picking") return "";
  if (comparePick.length < 2) return "Pick 2–3 papers to compare.";
  return comparePick.length >= COMPARE_MAX ? "Three papers is the limit." : "";
}
function openComparePicker(): void {
  compareState = "picking";
  compareNote = "";
  renderCompareBar();
  $<HTMLInputElement>("ask-compare-input").focus();
}
function addComparePaper(paper: PaperHit): void {
  $<HTMLInputElement>("ask-compare-input").value = "";
  closeSuggest("ask-compare-suggest");
  if (comparePick.length >= COMPARE_MAX || comparePick.some((picked) => picked.id === paper.paper_id)) {
    renderCompareBar();
    return;
  }
  comparePick = [...comparePick, { id: paper.paper_id, title: paper.title || paper.paper_id }];
  compareNote = "";
  renderCompareBar();
}
// Dropping a chip changes which papers are being compared, so it cannot leave a
// stale conversation on screen: the comparison ends and the reduced set goes back
// to the picker. Dropping the last one closes the picker altogether.
function dropComparePaper(paperId: string): void {
  comparePick = comparePick.filter((paper) => paper.id !== paperId);
  leaveComparison(comparePick.length > 0);
}
// Return to the plain corpus conversation. `keepPicking` leaves the bar open on
// whatever chips remain; otherwise the bar closes and the chips go with it.
function leaveComparison(keepPicking: boolean): void {
  compareActive = null;
  compareState = keepPicking ? "picking" : "off";
  if (!keepPicking) comparePick = [];
  chatScope = CORPUS;
  $("ask-chat-scope").textContent = "Across the corpus";
  renderCompareBar();
  // A comparison is left for good — there is no way back to this transcript, and
  // the next one starts its own scope under the same key. So it goes the way a
  // deleted paper's scope goes: any live stream stopped, the scope dropped.
  corpusChat.forget(COMPARE);
  corpusChat.show(CORPUS);
  void corpusChat.hydrate(CORPUS);
}
async function startComparison(): Promise<void> {
  if (comparePick.length < 2) return;
  compareActive = [...comparePick];
  compareState = "active";
  chatScope = COMPARE;
  compareNote = "";
  $("ask-chat-scope").textContent = "Comparing: " + compareLabel(compareActive);
  closeSuggest("ask-compare-suggest");
  renderCompareBar();
  // Each comparison is its own scope, not a continuation of the last one.
  corpusChat.forget(COMPARE);
  corpusChat.show(COMPARE);
  const convId = await corpusChat.startConversation(COMPARE);
  if (!convId) {
    // A comparison exists only as a stored conversation, so a server that cannot
    // hold one cannot compare. Say so quietly and hand the corpus back.
    compareNote = "This server cannot hold a comparison — its chat provider has no stored conversations.";
    leaveComparison(true);
    return;
  }
  $("ask-chat-input").focus();
}
function wireCompare(): void {
  $("ask-compare-toggle").addEventListener("click", openComparePicker);
  wirePaperTypeahead("ask-compare-input", "ask-compare-suggest", addComparePaper);
  $("ask-compare-start").addEventListener("click", () => void startComparison());
  $("ask-compare-cancel").addEventListener("click", () => leaveComparison(false));
  renderCompareBar();
}

function isAskMode(value: string | undefined): value is AskMode {
  return value === "chat" || value === "report" || value === "search";
}
function rememberedMode(): AskMode {
  try {
    const stored = localStorage.getItem(MODE_KEY) ?? undefined;
    if (isAskMode(stored)) return stored;
  } catch {
    /* private mode */
  }
  return "chat";
}
// Switching modes swaps which surface owns the view. It never cancels a running
// synthesis or search — those keep their busy state and land in the result
// region whenever the reader comes back to it.
function setAskMode(mode: AskMode): void {
  askMode = mode;
  try {
    localStorage.setItem(MODE_KEY, mode);
  } catch {
    /* private mode */
  }
  $("ask-mode-seg")
    .querySelectorAll<HTMLButtonElement>("button")
    .forEach((button) => {
      button.setAttribute("aria-pressed", String(button.dataset.askMode === mode));
    });
  $("ask-lede").textContent = MODE_LEDE[mode];
  $("ask-form").hidden = mode === "chat";
  $("ask-report-result").hidden = mode !== "report";
  $("ask-search-result").hidden = mode !== "search";
  $("ask-chat").hidden = mode !== "chat";
  // The one-paper filter narrows a ranking of passages; Report has no such
  // ranking to narrow, so it only exists where it means something.
  $("ask-paper-ctl").hidden = mode !== "search";
  $("ask-btn").hidden = mode !== "report";
  $("search-btn").hidden = mode !== "search";
  if (mode === "chat") corpusChat.show(chatScope);
}
// Attaching the transcript is free; fetching it is not, so only entering the
// mode — never merely wiring it up — goes to the server.
function enterChat(): void {
  corpusChat.show(chatScope);
  void corpusChat.hydrate(chatScope);
  $("ask-chat-input").focus();
}

function readControls(): AskControls {
  const active = $("mode-seg").querySelector<HTMLElement>('[aria-pressed="true"]');
  return {
    query: $<HTMLInputElement>("ask-query").value.trim(),
    mode: active?.dataset.mode || "balanced",
    retrievalMode: $<HTMLSelectElement>("retrieval-mode").value,
    topK: num($<HTMLInputElement>("top-k").value) || 10,
    yearMin: num($<HTMLInputElement>("year-min").value),
    yearMax: num($<HTMLInputElement>("year-max").value),
    venue: $<HTMLInputElement>("ask-venue").value.trim(),
    maxHops: num($<HTMLSelectElement>("max-hops").value) ?? 2,
    format: $<HTMLSelectElement>("output-format").value,
  };
}
function baseBody(c: AskControls): AskBody {
  const body: AskBody = { query: c.query, retrieval_mode: c.retrievalMode, top_k: c.topK, max_hops: c.maxHops };
  if (c.yearMin != null) body.year_min = c.yearMin;
  if (c.yearMax != null) body.year_max = c.yearMax;
  if (c.venue) body.venue = c.venue;
  return body;
}
function reportRegion(): HTMLElement {
  return $("ask-report-result");
}
function searchRegion(): HTMLElement {
  return $("ask-search-result");
}
function setBtnBusy(id: string, busy: boolean): void {
  const btn = $<HTMLButtonElement>(id);
  btn.disabled = busy;
  btn.classList.toggle("busy", busy);
  if (busy) btn.setAttribute("aria-busy", "true");
  else btn.removeAttribute("aria-busy");
}
function setAskBusy(b: boolean): void {
  askRunning = b;
  setBtnBusy("ask-btn", b);
}
function setSearchBusy(b: boolean): void {
  searchRunning = b;
  setBtnBusy("search-btn", b);
}
function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
function ruleLabel(text: string, meta?: string): string {
  return (
    '<div class="rule-label"><h2>' +
    esc(text) +
    "</h2>" +
    (meta ? '<span class="meta">' + esc(meta) + "</span>" : "") +
    "</div>"
  );
}
// =====================================================================
// Synthesis flow
// =====================================================================
function saveActiveAsk(active: ActiveAsk | null): void {
  try {
    if (active) localStorage.setItem(ACTIVE_ASK_KEY, JSON.stringify(active));
    else localStorage.removeItem(ACTIVE_ASK_KEY);
  } catch {
    /* private mode */
  }
}
function loadActiveAsk(): ActiveAsk | null {
  try {
    const active = JSON.parse(localStorage.getItem(ACTIVE_ASK_KEY) || "null") as ActiveAsk | null;
    return active?.jobId && active.controls?.query ? active : null;
  } catch {
    return null;
  }
}
function restoreControls(c: AskControls): void {
  $<HTMLInputElement>("ask-query").value = c.query;
  $<HTMLSelectElement>("retrieval-mode").value = c.retrievalMode;
  $<HTMLInputElement>("top-k").value = String(c.topK);
  $<HTMLInputElement>("year-min").value = c.yearMin == null ? "" : String(c.yearMin);
  $<HTMLInputElement>("year-max").value = c.yearMax == null ? "" : String(c.yearMax);
  $<HTMLInputElement>("ask-venue").value = c.venue;
  $<HTMLSelectElement>("max-hops").value = String(c.maxHops);
  $<HTMLSelectElement>("output-format").value = c.format;
  $("mode-seg")
    .querySelectorAll<HTMLButtonElement>("button")
    .forEach((button) => {
      button.setAttribute("aria-pressed", String(button.dataset.mode === c.mode));
    });
}

async function monitorAsk(active: ActiveAsk, myRun: number): Promise<void> {
  const { jobId, controls: c, startedAt } = active;
  let cancelled = false;
  const stale = (): boolean => cancelled || myRun !== askRun;
  setAskBusy(true);
  const region = reportRegion();
  region.innerHTML = ruleLabel("Answer");
  const wl = new Worklog(region);
  const cancelRow = el('<div style="margin-top:8px"><button type="button" class="btn ghost">Cancel</button></div>');
  region.appendChild(cancelRow);
  let stageIdx = -1;
  const advanceStage = (): void => {
    const elapsed = (Date.now() - startedAt) / 1000;
    let idx = 0;
    for (let i = 0; i < STAGES.length; i++) if (elapsed >= STAGES[i][0]) idx = i;
    if (idx !== stageIdx) {
      stageIdx = idx;
      wl.status(STAGES[idx][1]);
    }
  };
  advanceStage();
  const stageTimer = setInterval(advanceStage, 1000);
  const streamAbort = new AbortController();
  const monitorTimer = setTimeout(() => {
    if (stale()) return;
    finish("error");
    region.innerHTML =
      ruleLabel("Answer") + errorBlock("Synthesis is taking too long.", "Try again, or refresh to reconnect.");
  }, ASK_MONITOR_TIMEOUT_MS);
  const finish = (fn: "done" | "error"): void => {
    if (myRun !== askRun) return;
    clearInterval(stageTimer);
    clearTimeout(monitorTimer);
    streamAbort.abort();
    wl[fn === "error" ? "fail" : "done"]();
    cancelRow.remove();
    askCancel = null;
    setAskBusy(false);
    saveActiveAsk(null);
  };
  const cancel = (): void => {
    if (stale()) return;
    cancelled = true;
    void api("/synthesize/jobs/" + encodeURIComponent(jobId) + "/cancel", { method: "POST" }).catch(() => {});
    finish("error");
  };
  askCancel = cancel;
  cancelRow.querySelector<HTMLButtonElement>("button")!.addEventListener("click", () => {
    cancel();
    region.innerHTML = ruleLabel("Answer") + '<div class="state-quiet">Synthesis cancelled.</div>';
  });
  try {
    await sseStream<SynthesisJob>(
      "/synthesize/jobs/" + encodeURIComponent(jobId) + "/stream",
      undefined,
      (event, job) => {
        if (event !== "job" || stale()) return;
        if (job.status === "pending" || job.status === "running") return;
        if (job.status === "completed" && job.result) {
          finish("done");
          renderSynthesis(job.result, c);
        } else if (job.status === "cancelled") {
          finish("done");
          region.innerHTML = ruleLabel("Answer") + '<div class="state-quiet">Synthesis cancelled.</div>';
        } else {
          finish("error");
          region.innerHTML =
            ruleLabel("Answer") +
            errorBlock(
              "Synthesis failed.",
              job.error || (job.failure_code ? "(" + job.failure_code + ")" : "No detail given."),
            );
        }
      },
      streamAbort.signal,
    );
  } catch (e) {
    if (stale() || (e instanceof DOMException && e.name === "AbortError")) return;
    clearInterval(stageTimer);
    wl.fail();
    cancelRow.remove();
    askCancel = null;
    setAskBusy(false);
    region.innerHTML =
      ruleLabel("Answer") + errorBlock("Lost track of the synthesis job.", errorMessage(e) + " Refresh to reconnect.");
  }
}

async function runAsk(ev?: Event): Promise<void> {
  if (ev) ev.preventDefault();
  if (askRunning) return;
  const c = readControls();
  if (!c.query) {
    $<HTMLInputElement>("ask-query").focus();
    return;
  }
  const myRun = ++askRun;
  const stale = (): boolean => myRun !== askRun;
  setAskBusy(true);
  const region = reportRegion();
  region.innerHTML = ruleLabel("Answer");
  const cancelRow = el(
    '<div class="state-quiet">Starting synthesis… <button type="button" class="btn ghost">Cancel</button></div>',
  );
  region.appendChild(cancelRow);
  let cancelled = false;
  askCancel = () => {
    cancelled = true;
    askCancel = null;
    setAskBusy(false);
  };
  cancelRow.querySelector<HTMLButtonElement>("button")!.addEventListener("click", () => {
    askCancel?.();
    region.innerHTML = ruleLabel("Answer") + '<div class="state-quiet">Synthesis cancelled.</div>';
  });
  const body = baseBody(c);
  body.mode = c.mode;
  body.output_format = c.format;
  body.expand_citations = true;
  body.include_citation_contexts = true;
  // Prefer the async job resource; fall back to sync on 404.
  let created: CreatedJob | null = null;
  try {
    created = await api<CreatedJob>("/synthesize/jobs", { method: "POST", body: { ...body } });
  } catch (e) {
    if (stale() || cancelled) return;
    if (!(e instanceof ApiError && e.status === 404)) {
      setAskBusy(false);
      region.innerHTML = ruleLabel("Answer") + errorBlock("Synthesis failed to start.", errorMessage(e));
      return;
    }
  }
  if (stale()) return;
  if (cancelled) {
    if (created?.job_id) {
      void api("/synthesize/jobs/" + encodeURIComponent(created.job_id) + "/cancel", { method: "POST" }).catch(
        () => {},
      );
    }
    return;
  }
  if (!created || !created.job_id) {
    // Synchronous fallback.
    try {
      const data = await api<SynthesisResult>("/synthesize", { method: "POST", body: { ...body } });
      if (stale()) return;
      setAskBusy(false);
      renderSynthesis(data, c);
    } catch (e) {
      if (stale()) return;
      setAskBusy(false);
      region.innerHTML = ruleLabel("Answer") + errorBlock("Synthesis failed.", errorMessage(e));
    }
    return;
  }
  askCancel = null;
  const active = { jobId: created.job_id, controls: c, startedAt: Date.now() };
  saveActiveAsk(active);
  await monitorAsk(active, myRun);
}
function errorBlock(title: string, detail?: string): string {
  return '<div class="error-state"><strong>' + esc(title) + "</strong>" + esc(detail || "") + "</div>";
}
// =====================================================================
// Rendering results
// =====================================================================
function isRefusal(data: SynthesisResult): boolean {
  if (data.verification_status === "failed") return true;
  return /insufficient grounded evidence/i.test(String(data.answer || ""));
}
function renderSynthesis(data: SynthesisResult, controls: AskControls): void {
  const region = reportRegion();
  region.innerHTML = "";
  const sources = data.sources || [];
  if (isRefusal(data)) {
    renderNoAnswer(region, data, controls);
  } else {
    renderAnswer(region, data);
  }
  // Sources are shown either way — they are what the system actually read.
  const srcWrap = el("<div></div>");
  srcWrap.innerHTML = ruleLabel("Sources", sources.length + " retrieved");
  srcWrap.appendChild(sourceList(sources));
  region.appendChild(srcWrap);
  const dbg = data.retrieval_debug || {};
  const diag = el(
    '<details class="fold"><summary>Timing &amp; diagnostics</summary><div class="fold-body"><div class="metric-row"></div></div></details>',
  );
  const row = diag.querySelector<HTMLElement>(".metric-row")!;
  row.appendChild(metric(fmtMs(dbg.retrieval_ms), "retrieval"));
  row.appendChild(metric(fmtMs(dbg.synthesis_ms), "synthesis"));
  if (typeof dbg.retrieved_count === "number") row.appendChild(metric(String(dbg.retrieved_count), "retrieved"));
  if (typeof data.hallucination_rate === "number") {
    row.appendChild(
      metric((data.hallucination_rate * 100).toFixed(0) + "%", "hallucination", data.hallucination_rate > 0),
    );
  }
  if (dbg.mode) row.appendChild(metric(String(dbg.mode), "mode"));
  region.appendChild(diag);
}
function metric(val: string, lbl: string, warn = false): HTMLElement {
  return el(
    '<div class="metric' +
      (warn ? " warn" : "") +
      '"><span class="m-val">' +
      esc(val) +
      '</span><span class="m-lbl">' +
      esc(lbl) +
      "</span></div>",
  );
}
function renderAnswer(region: HTMLElement, data: SynthesisResult): void {
  const sources = data.sources || [];
  const vs = data.verification_status;
  const head = el("<div></div>");
  head.innerHTML = ruleLabel("Answer");
  if (vs && VERIFY[vs]) {
    head
      .querySelector<HTMLElement>(".rule-label")!
      .insertBefore(
        el('<span class="verdict ' + esc(vs) + '">' + VERIFY[vs] + "</span>"),
        head.querySelector(".rule-label .meta"),
      );
  }
  region.appendChild(head);
  const ans = el('<div class="answer-block"></div>');
  ans.innerHTML = renderMarkdown(data.answer || "", {
    validMarker: (m: string) => {
      const n = parseInt(m.slice(1), 10);
      return n >= 1 && n <= sources.length;
    },
  });
  ans.querySelectorAll<HTMLElement>(".cite[data-marker]").forEach((chip) => {
    chip.addEventListener("click", () => flashSource(chip.dataset.marker));
    chip.addEventListener("mouseenter", () => highlightSource(chip.dataset.marker, true));
    chip.addEventListener("mouseleave", () => highlightSource(chip.dataset.marker, false));
  });
  region.appendChild(ans);
  const claims = data.claims || [];
  if (claims.length) {
    const wrap = el("<div></div>");
    wrap.innerHTML = ruleLabel("Claim support", String(claims.length));
    wrap.appendChild(
      el(
        '<div class="claim-legend">' +
          '<span class="lg direct">supported</span>' +
          '<span class="lg cited_unverified">cited · unverified</span>' +
          '<span class="lg unsupported">unsupported</span></div>',
      ),
    );
    const listEl = el('<div class="claim-list"></div>');
    for (const cm of claims) {
      const st = cm.support_status || "unsupported";
      const refs = (cm.source_ids || []).join(", ");
      listEl.appendChild(
        el(
          '<div class="claim ' +
            esc(st) +
            '">' +
            esc(cm.claim) +
            (refs ? '<span class="refs">' + esc(refs) + "</span>" : "") +
            '<span class="cstatus">' +
            esc(CLAIM_STATUS[st] || st) +
            "</span></div>",
        ),
      );
    }
    wrap.appendChild(listEl);
    region.appendChild(wrap);
  }
}
function renderNoAnswer(region: HTMLElement, data: SynthesisResult, controls: AskControls): void {
  const sources = data.sources || [];
  const box = el(
    '<div class="no-answer"><h2>No grounded answer.</h2>' +
      "<p>The corpus was searched and " +
      (sources.length
        ? sources.length +
          " candidate source" +
          (sources.length === 1 ? "" : "s") +
          " came back, but none of them actually support an answer to this question. Rather than guess, SciQuery stops here."
        : "nothing relevant came back, so there is nothing to ground an answer on.") +
      '</p><div class="actions"></div></div>',
  );
  const actions = box.querySelector<HTMLElement>(".actions")!;
  if (controls.yearMin != null || controls.yearMax != null) {
    const b = el('<button type="button" class="btn ghost">Drop the year filter</button>');
    b.addEventListener("click", () => {
      $<HTMLInputElement>("year-min").value = "";
      $<HTMLInputElement>("year-max").value = "";
      runAsk();
    });
    actions.appendChild(b);
  }
  if (controls.venue) {
    const b = el('<button type="button" class="btn ghost">Drop the venue filter</button>');
    b.addEventListener("click", () => {
      $<HTMLInputElement>("ask-venue").value = "";
      runAsk();
    });
    actions.appendChild(b);
  }
  if (controls.retrievalMode !== "hybrid") {
    const b = el('<button type="button" class="btn ghost">Retry with hybrid retrieval</button>');
    b.addEventListener("click", () => {
      $<HTMLSelectElement>("retrieval-mode").value = "hybrid";
      runAsk();
    });
    actions.appendChild(b);
  }
  const searchBtn = el('<button type="button" class="btn ghost">Search papers instead</button>');
  searchBtn.addEventListener("click", () => {
    setAskMode("search"); // the offer is a mode change, so the control agrees with it
    void runSearch();
  });
  actions.appendChild(searchBtn);
  const growBtn = el('<button type="button" class="btn ghost">Grow the corpus</button>');
  growBtn.addEventListener("click", () => {
    $<HTMLDetailsElement>("grow-fold").open = true;
    $("grow-fold").scrollIntoView({ behavior: "smooth", block: "center" });
  });
  actions.appendChild(growBtn);
  region.appendChild(box);
}
// ---------- retrieval transparency ----------
function locationLine(item: RetrievalDetail): string {
  const parts: string[] = [];
  if (item.section) parts.push(item.section);
  const start = item.page_start;
  const end = item.page_end;
  if (typeof start === "number") {
    parts.push(typeof end === "number" && end !== start ? "pp. " + start + "–" + end : "p. " + start);
  }
  return parts.join(" · ");
}
function channelBars(breakdown: Record<string, number>): HTMLElement {
  const rows = Object.entries(breakdown).filter(([, value]) => typeof value === "number" && Number.isFinite(value));
  // Bars are relative to the strongest channel in this row, so the shape of the
  // fusion reads at a glance whatever the absolute scale happens to be.
  const scale = Math.max(...rows.map(([, value]) => Math.abs(value)), Number.EPSILON);
  const box = el('<div class="chan-bars"></div>');
  for (const [name, value] of rows) {
    const width = Math.max(1, Math.round((Math.abs(value) / scale) * 100));
    box.appendChild(
      el(
        '<div class="chan-row"><span class="chan-lbl mono">' +
          esc(name) +
          '</span><span class="chan-bar"><span class="chan-fill' +
          (value < 0 ? " neg" : "") +
          '" style="width:' +
          width +
          '%"></span></span><span class="chan-val mono">' +
          esc(value.toFixed(3)) +
          "</span></div>",
      ),
    );
  }
  return box;
}
// `withLocation` is false where the caller already prints the attribution as
// part of the row — a passage quote carries its section and page above the fold,
// so repeating them inside it would be noise.
function retrievalDisclosure(item: RetrievalDetail, withLocation = true): HTMLElement | null {
  const breakdown = item.score_breakdown || {};
  const channels = Object.keys(breakdown).length;
  const location = withLocation ? locationLine(item) : "";
  if (!channels && !item.explanation && !location) return null;
  const fold = el(
    '<details class="fold retr-fold"><summary>How this was retrieved</summary>' +
      '<div class="fold-body retr-body"></div></details>',
  );
  const body = fold.querySelector<HTMLElement>(".retr-body")!;
  if (item.explanation) body.appendChild(el('<p class="retr-why">' + esc(item.explanation) + "</p>"));
  if (channels) body.appendChild(channelBars(breakdown));
  if (location) body.appendChild(el('<div class="retr-loc mono">' + esc(location) + "</div>"));
  return fold;
}
// ---------- sources ----------
function sourceList(sources: Source[]): HTMLElement {
  if (!sources.length) return el('<div class="state-quiet">Nothing was retrieved.</div>');
  const list = el('<div class="source-list"></div>');
  sources.forEach((s, i) => {
    const n = i + 1;
    const row = el('<div class="source-row" data-marker="S' + n + '"></div>');
    row.appendChild(el('<span class="s-num">[S' + n + "]</span>"));
    const main = el('<div style="min-width:0"></div>');
    const t = el('<button type="button" class="s-title">' + esc(s.title || s.paper_id) + "</button>");
    t.addEventListener("click", () => openPaperDrawer(s.paper_id));
    main.appendChild(t);
    const sub = [];
    const who = authorsLine(s.authors, 3);
    if (who) sub.push(esc(who));
    if (s.year) sub.push(esc(s.year));
    if (typeof s.retrieval_score === "number")
      sub.push('<span class="score">' + fmtScore(s.retrieval_score) + "</span>");
    if (sub.length) main.appendChild(el('<div class="s-sub">' + sub.join(" · ") + "</div>"));
    if (s.citation_context) main.appendChild(el('<div class="s-ctx">' + esc(s.citation_context) + "</div>"));
    const why = retrievalDisclosure(s);
    if (why) main.appendChild(why);
    row.appendChild(main);
    list.appendChild(row);
  });
  return list;
}
function sourceRow(marker: string | undefined): HTMLElement | null {
  return reportRegion().querySelector('.source-row[data-marker="' + marker + '"]');
}
function flashSource(marker: string | undefined): void {
  const row = sourceRow(marker);
  if (!row) return;
  row.scrollIntoView({ behavior: "smooth", block: "center" });
  row.classList.remove("flash");
  void row.offsetWidth;
  row.classList.add("flash");
}
function highlightSource(marker: string | undefined, on: boolean): void {
  const row = sourceRow(marker);
  if (row) row.style.background = on ? "color-mix(in srgb, var(--jump) 7%, transparent)" : "";
}
// =====================================================================
// Search passages
// =====================================================================
// What comes back is a ranking of chunks, not of papers, and the view says so.
const SEARCH_LABEL = "Passages";
function plural(n: number, noun: string): string {
  return n + " " + noun + (n === 1 ? "" : "s");
}

// ---------- the one-paper filter ----------
// `paper_id` is honoured on every retrieval channel, so picking a paper narrows
// the ranking itself rather than hiding rows after the fact. Search-only, and
// the chip is the whole of its state — nothing is remembered across reloads.
let paperFilter: { id: string; title: string } | null = null;

function closeSuggest(boxId: string): void {
  const box = $(boxId);
  box.hidden = true;
  box.innerHTML = "";
}
// One paper typeahead: type, see matching papers, pick one. Both the Search
// mode's one-paper filter and the comparison picker are this — only what a pick
// means differs.
function wirePaperTypeahead(inputId: string, boxId: string, pick: (paper: PaperHit) => void): void {
  const input = $<HTMLInputElement>(inputId);
  const box = $(boxId);
  let token = 0; // discard out-of-order typeahead responses
  const search = debounce(async () => {
    const mine = ++token;
    const q = input.value.trim();
    if (!q) {
      closeSuggest(boxId);
      return;
    }
    let papers: PaperHit[];
    try {
      papers = await api<PaperHit[]>("/papers?limit=8&query=" + encodeURIComponent(q));
    } catch {
      // Say so rather than leaving the last query's hits sitting there as if
      // they still answered what was typed.
      if (mine !== token) return;
      box.innerHTML = '<div class="sg-empty mono">paper lookup unavailable — is the API up?</div>';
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
        pick(p);
      });
      box.appendChild(button);
    }
    box.hidden = false;
  }, 220);
  input.addEventListener("input", search);
  // Enter must never fall through to the enclosing form with a half-typed paper
  // name and nothing picked. Take the first suggestion instead — that is what
  // the reader is looking at.
  input.addEventListener("keydown", (event: KeyboardEvent) => {
    if (event.key === "Escape") {
      closeSuggest(boxId);
      return;
    }
    if (event.key !== "Enter") return;
    event.preventDefault();
    box.querySelector<HTMLButtonElement>("button")?.click();
  });
  document.addEventListener("click", (event: MouseEvent) => {
    if (!box.hidden && event.target instanceof Node && !box.contains(event.target) && event.target !== input) {
      box.hidden = true;
    }
  });
}
function setPaperFilter(next: { id: string; title: string } | null): void {
  paperFilter = next;
  $<HTMLInputElement>("ask-paper-input").value = "";
  $<HTMLInputElement>("ask-paper-input").hidden = !!next;
  $("ask-paper-chip").hidden = !next;
  if (next) $("ask-paper-chip-label").textContent = next.title;
  closeSuggest("ask-paper-suggest");
  // Changing the filter is a request to see the narrowed ranking, so it runs —
  // but only once there is a question to run, and never on top of a live search.
  if ($<HTMLInputElement>("ask-query").value.trim()) {
    abortSearch();
    void runSearch();
  }
}
function wirePaperFilter(): void {
  wirePaperTypeahead("ask-paper-input", "ask-paper-suggest", (p) => {
    setPaperFilter({ id: p.paper_id, title: p.title || p.paper_id });
  });
  $("ask-paper-clear").addEventListener("click", () => {
    setPaperFilter(null);
  });
}
async function runSearch(): Promise<void> {
  if (searchRunning) return;
  const c = readControls();
  const queryInput = $<HTMLInputElement>("ask-query");
  queryInput.setCustomValidity(c.query.length && c.query.length < 3 ? "Enter at least 3 characters." : "");
  if (!c.query || !queryInput.reportValidity()) {
    queryInput.focus();
    return;
  }
  setSearchBusy(true);
  const region = searchRegion();
  region.innerHTML = ruleLabel(SEARCH_LABEL);
  const control = new AbortController();
  searchAbort = control;
  const busyRow = el(
    '<div class="state-quiet">' +
      busyLine("ranking passages…", '<button type="button" class="quiet-cancel">Cancel</button>') +
      "</div>",
  );
  busyRow.querySelector<HTMLButtonElement>("button")!.addEventListener("click", () => {
    abortSearch();
    region.innerHTML = ruleLabel(SEARCH_LABEL) + '<div class="state-quiet">Search cancelled.</div>';
  });
  region.appendChild(busyRow);
  const body = baseBody(c);
  body.mode = c.mode;
  body.max_results = c.topK;
  if (paperFilter) body.paper_id = paperFilter.id;
  try {
    const data = await api<SearchResponse>("/search", { method: "POST", body: { ...body }, signal: control.signal });
    // A cancel owns the region now; drop the late response.
    if (control.signal.aborted) return;
    const groups = groupPassages((data && data.results) || []);
    const passages = groups.reduce((total, group) => total + group.hits.length, 0);
    region.innerHTML = ruleLabel(
      SEARCH_LABEL,
      [
        plural(passages, "passage"),
        plural(groups.length, "paper"),
        data.mode || c.retrievalMode,
        data.operating_mode || c.mode,
      ].join(" · "),
    );
    const notes = degradationLine(data.diagnostics);
    if (notes) region.appendChild(notes);
    if (!groups.length) {
      region.appendChild(
        el(
          '<div class="state-quiet">' +
            (paperFilter
              ? "No passages in this paper matched. Clear the filter, or try another phrasing."
              : "No passages matched. Try another phrasing, a wider year range, or grow the corpus.") +
            "</div>",
        ),
      );
    } else {
      region.appendChild(resultList(groups));
    }
  } catch (e) {
    // abortSearch() already cleared the busy state and the caller owns the region.
    if (control.signal.aborted) return;
    region.innerHTML = ruleLabel(SEARCH_LABEL) + errorBlock("Search failed.", errorMessage(e));
  }
  if (searchAbort === control) searchAbort = null;
  setSearchBusy(false);
}
// Stops an in-flight search without writing to the region, so the caller decides
// what replaces it.
function abortSearch(): void {
  const control = searchAbort;
  if (!control) return;
  searchAbort = null;
  control.abort();
  setSearchBusy(false);
}
function degradationLine(diagnostics: SearchDiagnostics | null | undefined): HTMLElement | null {
  const codes = ((diagnostics && diagnostics.degradations) || []).filter(
    (code) => code !== "graph_node_budget_reached" && code !== "rerank_cap_exceeded",
  );
  if (!codes.length) return null;
  const notes = codes.map((code) => DEGRADATIONS[code] || channelNote(code) || code);
  return el('<div class="degrade-note mono">' + esc(notes.join(" · ")) + "</div>");
}
function channelNote(code: string): string | null {
  const channel = /^(.+)_channel_failed$/.exec(code);
  if (channel) return channel[1] + " channel failed — the remaining channels carried the search";
  return code.startsWith("graph_") ? "graph expansion degraded (" + code.slice(6) + ")" : null;
}
// ---------- passages ----------
// Chunk text arrives straight out of a PDF, so it can be empty, whitespace-only,
// or nothing but junk glyphs. Quoting that draws an empty box that still reads as
// evidence, so the junk goes here and the caller says "unreadable fragment"
// instead. Cleaning also folds the ragged line breaks a chunk carries, so a quote
// reads as prose rather than as a column of the original page.
// The junk: C0/C1 controls (tab and the newlines excepted — those are
// whitespace), the soft hyphen, bidi and zero-width marks, line and paragraph
// separators, the BOM, and the replacement character a failed decode leaves.
// biome-ignore lint/suspicious/noControlCharactersInRegex: stripping them is the point
const CHUNK_JUNK = /[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f-\u009f\u00ad\u200b-\u200f\u2028\u2029\ufeff\ufffd]/g;
function readableChunk(text: string | null | undefined): string {
  return String(text ?? "")
    .replace(CHUNK_JUNK, "")
    .replace(/\s+/g, " ")
    .trim();
}
interface PassageHit {
  result: SearchResult;
  // Cleaned chunk text; "" means there was nothing readable in it.
  text: string;
}
interface PaperGroup {
  paperId: string;
  hits: PassageHit[];
}
// Several passages from one paper are one paper in the ranking, not several.
// Grouping is adjacency-only, so the ranking order survives — a paper that lands
// at rank 1 and again at rank 7 keeps both positions. Two adjacent hits that
// would render identically (same paper, same readable text — including two
// unreadable fragments) are the same row twice, and collapse into one.
function groupPassages(results: SearchResult[]): PaperGroup[] {
  const groups: PaperGroup[] = [];
  let previous: string | null = null;
  for (const result of results) {
    const text = readableChunk(result.text);
    const key = result.paper_id + "\u0000" + text;
    if (key === previous) continue;
    previous = key;
    const last = groups[groups.length - 1];
    if (last && last.paperId === result.paper_id) last.hits.push({ result, text });
    else groups.push({ paperId: result.paper_id, hits: [{ result, text }] });
  }
  return groups;
}
// One retrieved chunk, quoted, with the section and page it was quoted from.
// `withScore` only where the head's score cannot stand for the whole group.
function passageBlock(hit: PassageHit, withScore: boolean): HTMLElement {
  const node = el('<div class="passage"></div>');
  node.appendChild(
    hit.text
      ? el('<blockquote class="p-quote">' + esc(hit.text) + "</blockquote>")
      : el('<div class="p-void">unreadable fragment — the stored chunk has no text</div>'),
  );
  const where = locationLine(hit.result);
  const bits: string[] = [];
  if (where) bits.push('<span class="p-where">' + esc(where) + "</span>");
  if (withScore) bits.push('<span class="p-score mono">' + fmtScore(hit.result.score) + "</span>");
  if (bits.length) node.appendChild(el('<div class="p-loc">' + bits.join("") + "</div>"));
  const why = retrievalDisclosure(hit.result, false);
  if (why) node.appendChild(why);
  return node;
}
function resultList(groups: PaperGroup[]): HTMLElement {
  const list = el('<div class="result-list"></div>');
  for (const group of groups) {
    const many = group.hits.length > 1;
    const row = el('<div class="result-row" data-paper-id="' + esc(group.paperId) + '"></div>');
    const head = el('<div class="r-head"></div>');
    // The title is unknown until /papers/{id} answers; show a skeleton rather
    // than a raw id that looks like a title. aria-label keeps the button named.
    const t = el(
      '<button type="button" class="r-title" aria-busy="true" aria-label="Open ' +
        esc(group.paperId) +
        '"><span class="skeleton-line" aria-hidden="true"></span></button>',
    );
    t.addEventListener("click", () => openPaperDrawer(group.paperId));
    head.appendChild(t);
    const meta = el('<div class="r-meta"></div>');
    if (many) meta.appendChild(el('<span class="r-count">' + plural(group.hits.length, "passage") + "</span>"));
    // Adjacency grouping keeps the ranking, so the first hit is the best one.
    meta.appendChild(
      el(
        '<span class="r-score" title="' +
          (many ? "Best passage score" : "Fused retrieval score") +
          '">' +
          fmtScore(group.hits[0].result.score) +
          "</span>",
      ),
    );
    head.appendChild(meta);
    row.appendChild(head);
    const passages = el('<div class="passages"></div>');
    for (const hit of group.hits) passages.appendChild(passageBlock(hit, many));
    row.appendChild(passages);
    list.appendChild(row);
    void enrich(row, group.paperId);
  }
  return list;
}
function paperMeta(paperId: string): Promise<PaperMetadata | null> {
  const cached = metaCache.get(paperId);
  if (cached) return cached;
  const pending = api<PaperMetadata>("/papers/" + encodeURIComponent(paperId)).catch(() => {
    // Don't cache a failure: the next search should be free to try again.
    metaCache.delete(paperId);
    return null;
  });
  metaCache.set(paperId, pending);
  return pending;
}
async function enrich(row: HTMLElement, paperId: string): Promise<void> {
  const m = await paperMeta(paperId);
  const t = row.querySelector<HTMLElement>(".r-title")!;
  const head = row.querySelector<HTMLElement>(".r-head")!;
  t.removeAttribute("aria-busy");
  if (m?.title) {
    t.textContent = m.title;
    t.removeAttribute("aria-label");
  } else {
    // The id is the only label left; mark it raw so it does not read as a title.
    t.classList.add("raw-id");
    t.textContent = paperId;
  }
  const sub: string[] = [];
  if (!m) sub.push('<span class="r-note">metadata unavailable</span>');
  else if (!m.title) sub.push('<span class="r-note">title unavailable</span>');
  const line = metaLine(m);
  if (line) sub.push(esc(line));
  if (sub.length) head.insertAdjacentElement("afterend", el('<div class="r-sub">' + sub.join(" · ") + "</div>"));
}
// =====================================================================
// Grow the corpus
// =====================================================================
function pollJob(jobId: string, status: HTMLElement, label: string): void {
  if (growTimers.has(jobId)) return;
  const tick = async () => {
    let job: IngestJob;
    try {
      job = await api<IngestJob>("/jobs/" + encodeURIComponent(jobId));
    } catch (e) {
      statusLine(status, label + " — could not check the job: " + errorMessage(e), "error");
      growTimers.delete(jobId);
      return;
    }
    const counts = [
      job.papers_discovered != null ? job.papers_discovered + " found" : null,
      job.papers_processed != null ? job.papers_processed + " processed" : null,
      job.papers_failed ? job.papers_failed + " failed" : null,
    ]
      .filter(Boolean)
      .join(" · ");
    if (job.status === "pending" || job.status === "running") {
      statusLine(status, label + " — " + job.status + (counts ? " · " + counts : ""));
      growTimers.set(jobId, setTimeout(tick, 1500));
    } else {
      growTimers.delete(jobId);
      const bad = job.status === "failed" || job.status === "interrupted";
      if (!bad && job.papers_processed) emit("library-changed", null);
      let msg = label + " — " + job.status + (counts ? " · " + counts : "");
      if (bad && job.error_log && job.error_log.length) msg += " · " + job.error_log[job.error_log.length - 1];
      statusLine(status, msg, bad ? "error" : "success");
    }
  };
  growTimers.set(jobId, setTimeout(tick, 0));
}
async function addFromArxiv(): Promise<void> {
  const query = $<HTMLInputElement>("arxiv-query").value.trim();
  const max = num($<HTMLInputElement>("arxiv-max").value) || 10;
  const status = $("arxiv-status");
  if (!query) {
    statusLine(status, "Enter a query to fetch.", "error");
    return;
  }
  statusLine(status, "Queuing the arXiv job…");
  try {
    const data = await api<IngestCreatedJob>("/ingest/source", {
      method: "POST",
      body: { source: "arxiv", query, max_results: max },
    });
    pollJob(data.job_id, status, "arXiv fetch");
  } catch (e) {
    statusLine(status, "Could not queue: " + errorMessage(e), "error");
  }
}
async function startExpand(): Promise<void> {
  const status = $("expand-status");
  $<HTMLDetailsElement>("grow-fold").open = true;
  statusLine(status, "Estimating the expansion…");
  let preview: ExpandPreview;
  try {
    preview = await api<ExpandPreview>("/ingest/expand", { method: "POST", body: { dry_run: true } });
  } catch (e) {
    statusLine(status, "Preview failed: " + errorMessage(e), "error");
    return;
  }
  const candidates =
    preview.arxiv_candidate_count != null ? preview.arxiv_candidate_count : preview.candidate_count || 0;
  if (!candidates) {
    statusLine(status, "No arXiv-identified references to pull in yet.");
    return;
  }
  const go = await confirmDialog({
    title: "Grow the corpus?",
    body:
      "This ingests " +
      candidates +
      " arXiv paper(s) referenced by the corpus. Each one is downloaded, parsed and embedded, which takes a while.",
    confirmLabel: "Ingest " + candidates,
  });
  if (!go) {
    statusLine(status, "Expansion cancelled.");
    return;
  }
  statusLine(status, "Starting the expansion job…");
  try {
    const run = await api<ExpandRun>("/ingest/expand", { method: "POST", body: { dry_run: false } });
    if (run.job_id) pollJob(run.job_id, status, "Expansion");
    else statusLine(status, run.detail || "Nothing to expand.");
  } catch (e) {
    statusLine(status, "Expansion failed: " + errorMessage(e), "error");
  }
}
// =====================================================================
export function init(): void {
  // One box, and the mode decides what Enter means in it.
  $("ask-form").addEventListener("submit", (event) => {
    event.preventDefault();
    if (askMode === "search") void runSearch();
    else void runAsk();
  });
  $("search-btn").addEventListener("click", runSearch);
  wirePaperFilter();
  wireCompare();
  corpusChat.init();
  $("ask-mode-seg")
    .querySelectorAll<HTMLButtonElement>("button")
    .forEach((button) => {
      button.addEventListener("click", () => {
        if (!isAskMode(button.dataset.askMode)) return;
        setAskMode(button.dataset.askMode);
        if (button.dataset.askMode === "chat") enterChat();
      });
    });
  const activeAsk = loadActiveAsk();
  if (activeAsk) {
    restoreControls(activeAsk.controls);
    setAskMode("report");
    void monitorAsk(activeAsk, ++askRun);
  } else setAskMode(rememberedMode());
  $("mode-seg")
    .querySelectorAll<HTMLButtonElement>("button")
    .forEach((b) => {
      b.addEventListener("click", () => {
        $("mode-seg")
          .querySelectorAll<HTMLButtonElement>("button")
          .forEach((x) => {
            x.setAttribute("aria-pressed", String(x === b));
          });
      });
    });
  wireDropzone($("ask-drop"), $<HTMLInputElement>("ask-file"), $("ask-upload-status"), (data: UploadResult) => {
    emit("library-changed", data.paper_id);
    openPaperDrawer(data.paper_id);
  });
  $("arxiv-add").addEventListener("click", addFromArxiv);
  $("expand-btn").addEventListener("click", startExpand);
}
export function activate(): void {
  if (askMode === "chat") {
    // Re-entering the view re-attaches the transcript and, the first time,
    // fetches it: the stored conversation is what the panel renders from.
    enterChat();
    return;
  }
  if (!$<HTMLInputElement>("ask-query").value) $<HTMLInputElement>("ask-query").focus();
}
