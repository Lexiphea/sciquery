// Ask — corpus-wide grounded synthesis. Async job flow with polling and
// cancel (sync fallback for older servers), a worklog with staged progress,
// and an honest "no grounded answer" state instead of dressing a refusal up
// as an answer. Ask and Search are independent flows with their own busy state;
// they share one result region, so whichever starts last stops the other.
import { ApiError, api } from "./api.js";
import { $, authorsLine, busyLine, confirmDialog, el, esc, fmtMs, fmtScore, metaLine, num, statusLine } from "./dom.js";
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
}
// Retrieval provenance carried by a RetrievedItem: which channels scored it,
// why, and where in the paper it came from.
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
// Synthesis runs are generation-scoped. A Search takeover cancels the Ask and
// frees the Ask button while a poll may still be in flight, so a new Ask can
// start before the old one's request resolves; without a run id the old chain
// would re-arm the timer and render its answer over the new run's.
let askRun = 0;
const growTimers = new Map<string, ReturnType<typeof setTimeout>>();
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
function resultRegion(): HTMLElement {
  return $("ask-result");
}
// Ask and Search are independent flows: each disables only its own button.
// They do share one result region, so whichever starts last takes it over and
// stops the other rather than letting two writers race.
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
async function runAsk(ev?: Event): Promise<void> {
  if (ev) ev.preventDefault();
  if (askRunning) return;
  const c = readControls();
  if (!c.query) {
    $<HTMLInputElement>("ask-query").focus();
    return;
  }
  abortSearch(); // taking over the shared result region
  // This run's identity. Every async continuation below captures it and asks
  // whether it still owns the shared state — the result region, the Ask busy
  // state, `askCancel` — before touching any of it.
  const myRun = ++askRun;
  let cancelled = false;
  const stale = (): boolean => cancelled || myRun !== askRun;
  setAskBusy(true);
  const region = resultRegion();
  region.innerHTML = ruleLabel("Answer");
  const wl = new Worklog(region);
  const cancelRow = el('<div style="margin-top:8px"><button type="button" class="btn ghost">Cancel</button></div>');
  region.appendChild(cancelRow);
  const started = performance.now();
  let stageIdx = -1;
  const advanceStage = (sourceCount?: number): void => {
    const elapsed = (performance.now() - started) / 1000;
    let idx = 0;
    for (let i = 0; i < STAGES.length; i++) if (elapsed >= STAGES[i][0]) idx = i;
    if (idx !== stageIdx) {
      stageIdx = idx;
      wl.status(STAGES[idx][1] + (sourceCount ? " — " + sourceCount + " sources in hand" : ""));
    }
  };
  advanceStage();
  const body = baseBody(c);
  body.output_format = c.format;
  body.expand_citations = true;
  body.include_citation_contexts = true;
  let jobId: string | null = null;
  let jobTimer: ReturnType<typeof setTimeout> | null = null;
  const finish = (fn: "done" | "error"): void => {
    // Generation only: cancel() marks itself cancelled and still has to tear
    // its own run down.
    if (myRun !== askRun) return;
    if (jobTimer) {
      clearTimeout(jobTimer);
      jobTimer = null;
    }
    wl[fn === "error" ? "fail" : "done"]();
    cancelRow.remove();
    askCancel = null;
    setAskBusy(false);
  };
  // Stops the flow without touching the region, so a takeover can render its
  // own output over it; the Cancel button adds the "cancelled" note itself.
  const cancel = (): void => {
    if (stale()) return;
    cancelled = true;
    if (jobId) {
      api("/synthesize/jobs/" + encodeURIComponent(jobId) + "/cancel", { method: "POST" }).catch(() => {
        /* best effort */
      });
    }
    finish("error");
  };
  askCancel = cancel;
  cancelRow.querySelector<HTMLButtonElement>("button")!.addEventListener("click", () => {
    cancel();
    region.innerHTML = ruleLabel("Answer") + '<div class="state-quiet">Synthesis cancelled.</div>';
  });
  // Prefer the async job resource; fall back to sync on 404.
  let created: CreatedJob | null = null;
  try {
    created = await api<CreatedJob>("/synthesize/jobs", { method: "POST", body: { ...body } });
  } catch (e) {
    if (stale()) return;
    if (!(e instanceof ApiError && e.status === 404)) {
      finish("error");
      region.innerHTML = ruleLabel("Answer") + errorBlock("Synthesis failed to start.", errorMessage(e));
      return;
    }
  }
  if (stale()) return;
  if (!created || !created.job_id) {
    // Synchronous fallback.
    try {
      const data = await api<SynthesisResult>("/synthesize", { method: "POST", body: { ...body } });
      if (stale()) return;
      finish("done");
      renderSynthesis(data, c);
    } catch (e) {
      if (stale()) return;
      finish("error");
      region.innerHTML = ruleLabel("Answer") + errorBlock("Synthesis failed.", errorMessage(e));
    }
    return;
  }
  jobId = created.job_id;
  const poll = async () => {
    if (stale()) return;
    let job: SynthesisJob;
    try {
      job = await api<SynthesisJob>("/synthesize/jobs/" + encodeURIComponent(jobId));
    } catch (e) {
      if (stale()) return;
      finish("error");
      region.innerHTML = ruleLabel("Answer") + errorBlock("Lost track of the synthesis job.", errorMessage(e));
      return;
    }
    if (stale()) return;
    if (job.status === "pending" || job.status === "running") {
      advanceStage(job.result && job.result.sources ? job.result.sources.length : 0);
      jobTimer = setTimeout(poll, 1500);
      return;
    }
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
  };
  poll();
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
  const region = resultRegion();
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
  searchBtn.addEventListener("click", runSearch);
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
// A ranked row is an assertion about relevance; this is the receipt. Channel
// contributions as hairline bars, the ranker's own sentence, and the passage's
// place in the paper. Folded away, because most reading does not need it.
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
function retrievalDisclosure(item: RetrievalDetail): HTMLElement | null {
  const breakdown = item.score_breakdown || {};
  const channels = Object.keys(breakdown).length;
  const location = locationLine(item);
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
  return resultRegion().querySelector('.source-row[data-marker="' + marker + '"]');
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
// Search papers
// =====================================================================
async function runSearch(): Promise<void> {
  if (searchRunning) return;
  const c = readControls();
  if (!c.query) {
    $<HTMLInputElement>("ask-query").focus();
    return;
  }
  askCancel?.(); // taking over the shared result region
  setSearchBusy(true);
  const region = resultRegion();
  region.innerHTML = ruleLabel("Papers");
  const control = new AbortController();
  searchAbort = control;
  // Ranking is a stage-like wait — the row count is unknown until it lands —
  // so this is the spinner idiom, not a skeleton.
  const busyRow = el(
    '<div class="state-quiet">' +
      busyLine("ranking papers…", '<button type="button" class="quiet-cancel">Cancel</button>') +
      "</div>",
  );
  busyRow.querySelector<HTMLButtonElement>("button")!.addEventListener("click", () => {
    abortSearch();
    region.innerHTML = ruleLabel("Papers") + '<div class="state-quiet">Search cancelled.</div>';
  });
  region.appendChild(busyRow);
  const body = baseBody(c);
  body.mode = c.mode;
  body.max_results = c.topK;
  try {
    const data = await api<SearchResponse>("/search", { method: "POST", body: { ...body }, signal: control.signal });
    // A cancel or an Ask takeover owns the region now; drop the late response.
    if (control.signal.aborted) return;
    const results = (data && data.results) || [];
    region.innerHTML = ruleLabel(
      "Papers",
      results.length + " ranked · " + (data.mode || c.retrievalMode) + " · " + (data.operating_mode || c.mode),
    );
    const notes = degradationLine(data.diagnostics);
    if (notes) region.appendChild(notes);
    if (!results.length) {
      region.appendChild(
        el(
          '<div class="state-quiet">No papers matched. Try another phrasing, a wider year range, or grow the corpus.</div>',
        ),
      );
    } else {
      region.appendChild(resultList(results));
    }
  } catch (e) {
    // An abort is either the user's Cancel or an Ask takeover; abortSearch() has
    // already cleared the busy state and whoever aborted owns the region.
    if (control.signal.aborted) return;
    region.innerHTML = ruleLabel("Papers") + errorBlock("Search failed.", errorMessage(e));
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
  const codes = (diagnostics && diagnostics.degradations) || [];
  if (!codes.length) return null;
  const notes = codes.map((code) => DEGRADATIONS[code] || channelNote(code) || code);
  return el('<div class="degrade-note mono">' + esc(notes.join(" · ")) + "</div>");
}
function channelNote(code: string): string | null {
  const channel = /^(.+)_channel_failed$/.exec(code);
  if (channel) return channel[1] + " channel failed — the remaining channels carried the search";
  return code.startsWith("graph_") ? "graph expansion degraded (" + code.slice(6) + ")" : null;
}
function resultList(results: SearchResult[]): HTMLElement {
  const list = el('<div class="result-list"></div>');
  for (const r of results) {
    const row = el('<div class="result-row" data-paper-id="' + esc(r.paper_id) + '"></div>');
    const head = el('<div class="r-head"></div>');
    // The title is unknown until /papers/{id} answers; show a skeleton rather
    // than a raw id that looks like a title. aria-label keeps the button named.
    const t = el(
      '<button type="button" class="r-title" aria-busy="true" aria-label="Open ' +
        esc(r.paper_id) +
        '"><span class="skeleton-line" aria-hidden="true"></span></button>',
    );
    t.addEventListener("click", () => openPaperDrawer(r.paper_id));
    head.appendChild(t);
    head.appendChild(el('<span class="r-score" title="Fused retrieval score">' + fmtScore(r.score) + "</span>"));
    row.appendChild(head);
    if (r.text) row.appendChild(el('<p class="r-snippet">' + esc(r.text) + "</p>"));
    const why = retrievalDisclosure(r);
    if (why) row.appendChild(why);
    list.appendChild(row);
    void enrich(row, r.paper_id);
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
  const t = row.querySelector<HTMLElement>(".r-title");
  const head = row.querySelector<HTMLElement>(".r-head");
  if (!t || !head) return;
  t.removeAttribute("aria-busy");
  if (m?.title) {
    t.textContent = m.title;
    t.removeAttribute("aria-label");
  } else {
    // No title to show. The id is the only honest label left, marked as a raw
    // id and paired with a note so it is not mistaken for a real title.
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
  // A real cost decision — downloads and embeddings — so it keeps a confirm.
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
  $("ask-form").addEventListener("submit", runAsk);
  $("search-btn").addEventListener("click", runSearch);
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
    openPaperDrawer(data.paper_id);
  });
  $("arxiv-add").addEventListener("click", addFromArxiv);
  $("expand-btn").addEventListener("click", startExpand);
}
export function activate(): void {
  if (!$<HTMLInputElement>("ask-query").value) $<HTMLInputElement>("ask-query").focus();
}
