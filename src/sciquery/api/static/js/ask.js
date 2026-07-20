// Ask — corpus-wide grounded synthesis. Async job flow with polling and
// cancel (sync fallback for older servers), a worklog with staged progress,
// and an honest "no grounded answer" state instead of dressing a refusal up
// as an answer.
import { api, ApiError } from "./api.js";
import { $, el, esc, num, fmtScore, fmtMs, authorsLine, metaLine, statusLine } from "./dom.js";
import { renderMarkdown } from "./md.js";
import { Worklog } from "./worklog.js";
import { wireDropzone } from "./upload.js";
import { openPaperDrawer } from "./drawer.js";
const VERIFY = { verified: "verified", partial: "partially supported", failed: "unsupported" };
const CLAIM_STATUS = { direct: "supported", cited_unverified: "cited · unverified", unsupported: "unsupported" };
// Staged progress, inferred from elapsed time while the job polls.
const STAGES = [
    [0, "retrieving candidate passages"],
    [4, "weighing the evidence"],
    [11, "drafting the synthesis"],
    [24, "verifying claims against sources"],
];
const metaCache = new Map();
let running = false;
let cancelRequested = false;
let jobTimer = null;
const growTimers = new Map();
function readControls() {
    const active = $("mode-seg").querySelector('[aria-pressed="true"]');
    return {
        query: $("ask-query").value.trim(),
        mode: active?.dataset.mode || "balanced",
        retrievalMode: $("retrieval-mode").value,
        topK: num($("top-k").value) || 10,
        yearMin: num($("year-min").value),
        yearMax: num($("year-max").value),
        format: $("output-format").value,
    };
}
function baseBody(c) {
    const body = { query: c.query, retrieval_mode: c.retrievalMode, top_k: c.topK };
    if (c.yearMin != null)
        body.year_min = c.yearMin;
    if (c.yearMax != null)
        body.year_max = c.yearMax;
    return body;
}
function resultRegion() { return $("ask-result"); }
function setBusy(b) {
    running = b;
    $("ask-btn").disabled = b;
    $("search-btn").disabled = b;
}
function errorMessage(error) { return error instanceof Error ? error.message : String(error); }
function ruleLabel(text, meta) {
    return '<div class="rule-label"><h2>' + esc(text) + "</h2>" +
        (meta ? '<span class="meta">' + esc(meta) + "</span>" : "") + "</div>";
}
// =====================================================================
// Synthesis flow
// =====================================================================
async function runAsk(ev) {
    if (ev)
        ev.preventDefault();
    if (running)
        return;
    const c = readControls();
    if (!c.query) {
        $("ask-query").focus();
        return;
    }
    setBusy(true);
    cancelRequested = false;
    const region = resultRegion();
    region.innerHTML = ruleLabel("Answer");
    const wl = new Worklog(region);
    const cancelRow = el('<div style="margin-top:8px"><button type="button" class="btn ghost">Cancel</button></div>');
    region.appendChild(cancelRow);
    const started = performance.now();
    let stageIdx = -1;
    const advanceStage = (sourceCount) => {
        const elapsed = (performance.now() - started) / 1000;
        let idx = 0;
        for (let i = 0; i < STAGES.length; i++)
            if (elapsed >= STAGES[i][0])
                idx = i;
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
    let jobId = null;
    const finish = (fn) => {
        if (jobTimer) {
            clearTimeout(jobTimer);
            jobTimer = null;
        }
        wl[fn === "error" ? "fail" : "done"]();
        cancelRow.remove();
        setBusy(false);
    };
    cancelRow.querySelector("button").addEventListener("click", async () => {
        cancelRequested = true;
        if (jobId) {
            try {
                await api("/synthesize/jobs/" + encodeURIComponent(jobId) + "/cancel", { method: "POST" });
            }
            catch { /* best effort */ }
        }
        finish("error");
        region.innerHTML = ruleLabel("Answer") + '<div class="state-quiet">Synthesis cancelled.</div>';
    });
    // Prefer the async job resource; fall back to sync on 404.
    let created = null;
    try {
        created = await api("/synthesize/jobs", { method: "POST", body: { ...body } });
    }
    catch (e) {
        if (!(e instanceof ApiError && e.status === 404)) {
            finish("error");
            region.innerHTML = ruleLabel("Answer") + errorBlock("Synthesis failed to start.", errorMessage(e));
            return;
        }
    }
    if (!created || !created.job_id) {
        // Synchronous fallback.
        try {
            const data = await api("/synthesize", { method: "POST", body: { ...body } });
            if (cancelRequested)
                return;
            finish("done");
            renderSynthesis(data, c);
        }
        catch (e) {
            if (cancelRequested)
                return;
            finish("error");
            region.innerHTML = ruleLabel("Answer") + errorBlock("Synthesis failed.", errorMessage(e));
        }
        return;
    }
    jobId = created.job_id;
    const poll = async () => {
        if (cancelRequested)
            return;
        let job;
        try {
            job = await api("/synthesize/jobs/" + encodeURIComponent(jobId));
        }
        catch (e) {
            finish("error");
            region.innerHTML = ruleLabel("Answer") + errorBlock("Lost track of the synthesis job.", errorMessage(e));
            return;
        }
        if (cancelRequested)
            return;
        if (job.status === "pending" || job.status === "running") {
            advanceStage(job.result && job.result.sources ? job.result.sources.length : 0);
            jobTimer = setTimeout(poll, 1500);
            return;
        }
        if (job.status === "completed" && job.result) {
            finish("done");
            renderSynthesis(job.result, c);
        }
        else if (job.status === "cancelled") {
            finish("done");
            region.innerHTML = ruleLabel("Answer") + '<div class="state-quiet">Synthesis cancelled.</div>';
        }
        else {
            finish("error");
            region.innerHTML = ruleLabel("Answer") +
                errorBlock("Synthesis failed.", job.error || (job.failure_code ? "(" + job.failure_code + ")" : "No detail given."));
        }
    };
    poll();
}
function errorBlock(title, detail) {
    return '<div class="error-state"><strong>' + esc(title) + "</strong>" + esc(detail || "") + "</div>";
}
// =====================================================================
// Rendering results
// =====================================================================
function isRefusal(data) {
    if (data.verification_status === "failed")
        return true;
    return /insufficient grounded evidence/i.test(String(data.answer || ""));
}
function renderSynthesis(data, controls) {
    const region = resultRegion();
    region.innerHTML = "";
    const sources = data.sources || [];
    if (isRefusal(data)) {
        renderNoAnswer(region, data, controls);
    }
    else {
        renderAnswer(region, data);
    }
    // Sources are shown either way — they are what the system actually read.
    const srcWrap = el("<div></div>");
    srcWrap.innerHTML = ruleLabel("Sources", sources.length + " retrieved");
    srcWrap.appendChild(sourceList(sources));
    region.appendChild(srcWrap);
    const dbg = data.retrieval_debug || {};
    const diag = el('<details class="fold"><summary>Timing &amp; diagnostics</summary><div class="fold-body"><div class="metric-row"></div></div></details>');
    const row = diag.querySelector(".metric-row");
    row.appendChild(metric(fmtMs(dbg.retrieval_ms), "retrieval"));
    row.appendChild(metric(fmtMs(dbg.synthesis_ms), "synthesis"));
    if (typeof dbg.retrieved_count === "number")
        row.appendChild(metric(String(dbg.retrieved_count), "retrieved"));
    if (typeof data.hallucination_rate === "number") {
        row.appendChild(metric((data.hallucination_rate * 100).toFixed(0) + "%", "hallucination", data.hallucination_rate > 0));
    }
    if (dbg.mode)
        row.appendChild(metric(String(dbg.mode), "mode"));
    region.appendChild(diag);
}
function metric(val, lbl, warn = false) {
    return el('<div class="metric' + (warn ? " warn" : "") + '"><span class="m-val">' + esc(val) +
        '</span><span class="m-lbl">' + esc(lbl) + "</span></div>");
}
function renderAnswer(region, data) {
    const sources = data.sources || [];
    const vs = data.verification_status;
    const head = el("<div></div>");
    head.innerHTML = ruleLabel("Answer");
    if (vs && VERIFY[vs]) {
        head.querySelector(".rule-label").insertBefore(el('<span class="verdict ' + esc(vs) + '">' + VERIFY[vs] + "</span>"), head.querySelector(".rule-label .meta"));
    }
    region.appendChild(head);
    const ans = el('<div class="answer-block"></div>');
    ans.innerHTML = renderMarkdown(data.answer || "", {
        validMarker: (m) => {
            const n = parseInt(m.slice(1), 10);
            return n >= 1 && n <= sources.length;
        },
    });
    ans.querySelectorAll(".cite[data-marker]").forEach((chip) => {
        chip.addEventListener("click", () => flashSource(chip.dataset.marker));
        chip.addEventListener("mouseenter", () => highlightSource(chip.dataset.marker, true));
        chip.addEventListener("mouseleave", () => highlightSource(chip.dataset.marker, false));
    });
    region.appendChild(ans);
    const claims = data.claims || [];
    if (claims.length) {
        const wrap = el("<div></div>");
        wrap.innerHTML = ruleLabel("Claim support", String(claims.length));
        wrap.appendChild(el('<div class="claim-legend">' +
            '<span class="lg direct">supported</span>' +
            '<span class="lg cited_unverified">cited · unverified</span>' +
            '<span class="lg unsupported">unsupported</span></div>'));
        const listEl = el('<div class="claim-list"></div>');
        for (const cm of claims) {
            const st = cm.support_status || "unsupported";
            const refs = (cm.source_ids || []).join(", ");
            listEl.appendChild(el('<div class="claim ' + esc(st) + '">' + esc(cm.claim) +
                (refs ? '<span class="refs">' + esc(refs) + "</span>" : "") +
                '<span class="cstatus">' + esc(CLAIM_STATUS[st] || st) + "</span></div>"));
        }
        wrap.appendChild(listEl);
        region.appendChild(wrap);
    }
}
function renderNoAnswer(region, data, controls) {
    const sources = data.sources || [];
    const box = el('<div class="no-answer"><h2>No grounded answer.</h2>' +
        "<p>The corpus was searched and " +
        (sources.length
            ? sources.length + " candidate source" + (sources.length === 1 ? "" : "s") + " came back, but none of them actually support an answer to this question. Rather than guess, SciQuery stops here."
            : "nothing relevant came back, so there is nothing to ground an answer on.") +
        "</p><div class=\"actions\"></div></div>");
    const actions = box.querySelector(".actions");
    if (controls.yearMin != null || controls.yearMax != null) {
        const b = el('<button type="button" class="btn ghost">Drop the year filter</button>');
        b.addEventListener("click", () => { $("year-min").value = ""; $("year-max").value = ""; runAsk(); });
        actions.appendChild(b);
    }
    if (controls.retrievalMode !== "hybrid") {
        const b = el('<button type="button" class="btn ghost">Retry with hybrid retrieval</button>');
        b.addEventListener("click", () => { $("retrieval-mode").value = "hybrid"; runAsk(); });
        actions.appendChild(b);
    }
    const searchBtn = el('<button type="button" class="btn ghost">Search papers instead</button>');
    searchBtn.addEventListener("click", runSearch);
    actions.appendChild(searchBtn);
    const growBtn = el('<button type="button" class="btn ghost">Grow the corpus</button>');
    growBtn.addEventListener("click", () => {
        $("grow-fold").open = true;
        $("grow-fold").scrollIntoView({ behavior: "smooth", block: "center" });
    });
    actions.appendChild(growBtn);
    region.appendChild(box);
}
// ---------- sources ----------
function sourceList(sources) {
    if (!sources.length)
        return el('<div class="state-quiet">Nothing was retrieved.</div>');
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
        if (who)
            sub.push(esc(who));
        if (s.year)
            sub.push(esc(s.year));
        if (typeof s.retrieval_score === "number")
            sub.push('<span class="score">' + fmtScore(s.retrieval_score) + "</span>");
        if (sub.length)
            main.appendChild(el('<div class="s-sub">' + sub.join(" · ") + "</div>"));
        if (s.citation_context)
            main.appendChild(el('<div class="s-ctx">' + esc(s.citation_context) + "</div>"));
        row.appendChild(main);
        list.appendChild(row);
    });
    return list;
}
function sourceRow(marker) {
    return resultRegion().querySelector('.source-row[data-marker="' + marker + '"]');
}
function flashSource(marker) {
    const row = sourceRow(marker);
    if (!row)
        return;
    row.scrollIntoView({ behavior: "smooth", block: "center" });
    row.classList.remove("flash");
    void row.offsetWidth;
    row.classList.add("flash");
}
function highlightSource(marker, on) {
    const row = sourceRow(marker);
    if (row)
        row.style.background = on ? "color-mix(in srgb, var(--jump) 7%, transparent)" : "";
}
// =====================================================================
// Search papers
// =====================================================================
async function runSearch() {
    if (running)
        return;
    const c = readControls();
    if (!c.query) {
        $("ask-query").focus();
        return;
    }
    setBusy(true);
    const region = resultRegion();
    region.innerHTML = ruleLabel("Papers") +
        '<div class="state-quiet"><span class="spinner"></span>Ranking papers…</div>';
    const body = baseBody(c);
    body.mode = c.mode;
    body.max_results = c.topK;
    try {
        const data = await api("/search", { method: "POST", body: { ...body } });
        const results = (data && data.results) || [];
        region.innerHTML = ruleLabel("Papers", results.length + " ranked · " + (data.mode || c.retrievalMode) + " · " + (data.operating_mode || c.mode));
        if (!results.length) {
            region.appendChild(el('<div class="state-quiet">No papers matched. Try another phrasing, a wider year range, or grow the corpus.</div>'));
        }
        else {
            region.appendChild(resultList(results));
        }
    }
    catch (e) {
        region.innerHTML = ruleLabel("Papers") + errorBlock("Search failed.", errorMessage(e));
    }
    setBusy(false);
}
function resultList(results) {
    const list = el('<div class="result-list"></div>');
    for (const r of results) {
        const row = el('<div class="result-row" data-paper-id="' + esc(r.paper_id) + '"></div>');
        const head = el('<div class="r-head"></div>');
        const t = el('<button type="button" class="r-title">' + esc(r.paper_id) + "</button>");
        t.addEventListener("click", () => openPaperDrawer(r.paper_id));
        head.appendChild(t);
        head.appendChild(el('<span class="r-score" title="Fused retrieval score">' + fmtScore(r.score) + "</span>"));
        row.appendChild(head);
        row.appendChild(el('<div class="r-sub"></div>'));
        if (r.text)
            row.appendChild(el('<p class="r-snippet">' + esc(r.text) + "</p>"));
        list.appendChild(row);
        enrich(row, r.paper_id);
    }
    return list;
}
async function enrich(row, paperId) {
    if (!metaCache.has(paperId)) {
        try {
            metaCache.set(paperId, await api("/papers/" + encodeURIComponent(paperId)));
        }
        catch {
            metaCache.set(paperId, null);
        }
    }
    const m = metaCache.get(paperId);
    if (!m)
        return;
    const t = row.querySelector(".r-title");
    if (m.title)
        t.textContent = m.title;
    const line = metaLine(m);
    if (line)
        row.querySelector(".r-sub").textContent = line;
}
// =====================================================================
// Grow the corpus
// =====================================================================
function pollJob(jobId, status, label) {
    if (growTimers.has(jobId))
        return;
    const tick = async () => {
        let job;
        try {
            job = await api("/jobs/" + encodeURIComponent(jobId));
        }
        catch (e) {
            statusLine(status, label + " — could not check the job: " + errorMessage(e), "error");
            growTimers.delete(jobId);
            return;
        }
        const counts = [
            job.papers_discovered != null ? job.papers_discovered + " found" : null,
            job.papers_processed != null ? job.papers_processed + " processed" : null,
            job.papers_failed ? job.papers_failed + " failed" : null,
        ].filter(Boolean).join(" · ");
        if (job.status === "pending" || job.status === "running") {
            statusLine(status, label + " — " + job.status + (counts ? " · " + counts : ""));
            growTimers.set(jobId, setTimeout(tick, 1500));
        }
        else {
            growTimers.delete(jobId);
            const bad = job.status === "failed" || job.status === "interrupted";
            let msg = label + " — " + job.status + (counts ? " · " + counts : "");
            if (bad && job.error_log && job.error_log.length)
                msg += " · " + job.error_log[job.error_log.length - 1];
            statusLine(status, msg, bad ? "error" : "success");
        }
    };
    growTimers.set(jobId, setTimeout(tick, 0));
}
async function addFromArxiv() {
    const query = $("arxiv-query").value.trim();
    const max = num($("arxiv-max").value) || 10;
    const status = $("arxiv-status");
    if (!query) {
        statusLine(status, "Enter a query to fetch.", "error");
        return;
    }
    statusLine(status, "Queuing the arXiv job…");
    try {
        const data = await api("/ingest/source", { method: "POST", body: { source: "arxiv", query, max_results: max } });
        pollJob(data.job_id, status, "arXiv fetch");
    }
    catch (e) {
        statusLine(status, "Could not queue: " + errorMessage(e), "error");
    }
}
async function startExpand() {
    const status = $("expand-status");
    $("grow-fold").open = true;
    statusLine(status, "Estimating the expansion…");
    let preview;
    try {
        preview = await api("/ingest/expand", { method: "POST", body: { dry_run: true } });
    }
    catch (e) {
        statusLine(status, "Preview failed: " + errorMessage(e), "error");
        return;
    }
    const candidates = preview.arxiv_candidate_count != null
        ? preview.arxiv_candidate_count : (preview.candidate_count || 0);
    if (!candidates) {
        statusLine(status, "No arXiv-identified references to pull in yet.");
        return;
    }
    if (!window.confirm("Ingest " + candidates + " arXiv paper(s) referenced by the corpus?")) {
        statusLine(status, "Expansion cancelled.");
        return;
    }
    statusLine(status, "Starting the expansion job…");
    try {
        const run = await api("/ingest/expand", { method: "POST", body: { dry_run: false } });
        if (run.job_id)
            pollJob(run.job_id, status, "Expansion");
        else
            statusLine(status, run.detail || "Nothing to expand.");
    }
    catch (e) {
        statusLine(status, "Expansion failed: " + errorMessage(e), "error");
    }
}
// =====================================================================
export function init() {
    $("ask-form").addEventListener("submit", runAsk);
    $("search-btn").addEventListener("click", runSearch);
    $("mode-seg").querySelectorAll("button").forEach((b) => {
        b.addEventListener("click", () => {
            $("mode-seg").querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
        });
    });
    wireDropzone($("ask-drop"), $("ask-file"), $("ask-upload-status"), (data) => {
        openPaperDrawer(data.paper_id);
    });
    $("arxiv-add").addEventListener("click", addFromArxiv);
    $("expand-btn").addEventListener("click", startExpand);
}
export function activate() {
    if (!$("ask-query").value)
        $("ask-query").focus();
}
