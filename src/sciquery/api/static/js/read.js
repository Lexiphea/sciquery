// Read — the flagship view. Library sidebar, PDF.js viewer with a text
// layer, and a per-paper streaming chat whose worklog narrates every tool
// call. Citation chips are green when they jump inside the focused PDF and
// blue when they point at another corpus paper.

import { api, headOk, forgetHead, sseStream, ApiError } from "./api.js";
import { $, el, esc, debounce, authorsLine, scrim, toast } from "./dom.js";
import { renderMarkdown } from "./md.js";
import { Worklog } from "./worklog.js";
import { wireDropzone } from "./upload.js";
import { openPaperDrawer } from "./drawer.js";
import { on } from "./bus.js";

const STAGE_LABELS = {
  thinking: "thinking",
  searching_paper: "searching this paper",
  searching_corpus: "searching the corpus",
  drafting: "drafting",
};

let focusedId = null;
let focusedMeta = null;
let libraryLoaded = false;

// ---------- PDF viewer state ----------
let pdfjs = null;           // lazy-imported module
let pdfDoc = null;
let pdfPaperId = null;      // which paper the current doc belongs to
let pageWrappers = [];      // index 0 => page 1
let baseWidth = 612;        // page 1 width at scale 1
let baseHeight = 792;
let currentScale = 1;
let fitMode = true;
let observer = null;
let renderSeq = 0;          // invalidates in-flight renders on reload/zoom
const renderTasks = new Set(); // in-flight PDF.js RenderTasks, cancellable

// ---------- chat state ----------
const chats = new Map();    // paperId -> {messages, dom, streaming, controller}

function chatState(paperId) {
  if (!chats.has(paperId)) {
    const dom = el('<div class="chat-turns"></div>');
    dom.appendChild(el(
      '<div class="chat-empty">A conversation scoped to this paper.' +
      '<span class="hint">Ask about methods, results, limitations…</span></div>'
    ));
    chats.set(paperId, { messages: [], dom, streaming: false, controller: null });
  }
  return chats.get(paperId);
}

// =====================================================================
// Library
// =====================================================================

let libToken = 0; // discard out-of-order library search responses

async function loadLibrary(query) {
  const token = ++libToken;
  const list = $("lib-list");
  try {
    const papers = await api("/papers?limit=50" + (query ? "&query=" + encodeURIComponent(query) : ""));
    if (token !== libToken) return;
    renderLibrary(papers || [], query);
  } catch (e) {
    if (token !== libToken) return;
    list.innerHTML = "";
    list.appendChild(el('<div class="lib-empty">Could not load the library. ' + esc(e.message) + "</div>"));
  }
}

function renderLibrary(papers, query) {
  const list = $("lib-list");
  list.innerHTML = "";
  if (!papers.length) {
    list.appendChild(el('<div class="lib-empty">' +
      (query ? "No papers match “" + esc(query) + "”." : "The library is empty. Add a PDF below, or grow the corpus from the Ask view.") +
      "</div>"));
    return;
  }
  for (const p of papers) {
    const item = el(
      '<button type="button" class="lib-item" role="option" aria-selected="false">' +
      '<span class="li-title">' + esc(p.title || p.paper_id) + "</span>" +
      '<span class="li-sub">' +
      esc([authorsLine(p.authors, 1), p.year].filter(Boolean).join(" · ") || p.paper_id) +
      "</span></button>"
    );
    item.dataset.paperId = p.paper_id;
    if (p.paper_id === focusedId) item.setAttribute("aria-selected", "true");
    item.addEventListener("click", () => requestFocus(p.paper_id, p));
    list.appendChild(item);
    markPdfBadge(item, p.paper_id);
  }
}

async function markPdfBadge(item, paperId) {
  if (await headOk("/papers/" + encodeURIComponent(paperId) + "/pdf")) {
    const sub = item.querySelector(".li-sub");
    if (sub && !sub.querySelector(".li-pdf")) sub.appendChild(el('<span class="li-pdf">PDF</span>'));
  }
}

function markSelected() {
  $("lib-list").querySelectorAll(".lib-item").forEach((i) => {
    i.setAttribute("aria-selected", String(i.dataset.paperId === focusedId));
  });
}

// =====================================================================
// Focusing a paper
// =====================================================================

// Switching focus while a stream is running aborts it — that is the only
// destructive part (transcripts themselves persist per paper), so it is the
// only case that asks first.
function requestFocus(paperId, meta) {
  if (paperId === focusedId) { closeOverlays(); return; }
  const st = focusedId ? chats.get(focusedId) : null;
  if (st && st.streaming &&
      !window.confirm("A chat answer is still streaming for the focused paper. Switch anyway and stop it?")) {
    return;
  }
  if (st && st.streaming && st.controller) st.controller.abort();
  focusPaper(paperId, meta);
}

async function focusPaper(paperId, meta) {
  focusedId = paperId;
  focusedMeta = meta || null;
  try { localStorage.setItem("sciquery.read.paper", paperId); } catch { /* private mode */ }
  markSelected();
  closeOverlays();

  const title = $("reader-title");
  title.textContent = (meta && meta.title) || paperId;
  title.classList.add("focused");
  if (!meta || !meta.title) {
    api("/papers/" + encodeURIComponent(paperId))
      .then((p) => { if (focusedId === paperId) { focusedMeta = p; title.textContent = p.title || paperId; } })
      .catch(() => { /* keep the id */ });
  }

  swapChat(paperId);
  await loadPdf(paperId);
}

function swapChat(paperId) {
  const log = $("chat-log");
  log.replaceChildren(chatState(paperId).dom);
  $("chat-clear").hidden = chatState(paperId).messages.length === 0;
  log.scrollTop = log.scrollHeight;
}

// =====================================================================
// PDF viewer
// =====================================================================

async function ensurePdfjs() {
  if (pdfjs) return pdfjs;
  pdfjs = await import("/static/vendor/pdfjs/pdf.min.mjs");
  pdfjs.GlobalWorkerOptions.workerSrc = "/static/vendor/pdfjs/pdf.worker.min.mjs";
  return pdfjs;
}

function cancelRenderTasks() {
  for (const t of renderTasks) {
    try { t.cancel(); } catch { /* already settled */ }
  }
  renderTasks.clear();
}

function clearViewer() {
  renderSeq += 1;
  cancelRenderTasks();
  if (observer) { observer.disconnect(); observer = null; }
  if (pdfDoc) { pdfDoc.destroy().catch(() => {}); pdfDoc = null; }
  pdfPaperId = null;
  pageWrappers = [];
  $("pdf-pages").innerHTML = "";
  $("page-ind").hidden = true;
  $("zoom-tools").hidden = true;
  $("reader-state").innerHTML = "";
}

function readerState(html) {
  const node = $("reader-state");
  node.innerHTML = html;
  return node;
}

async function loadPdf(paperId) {
  clearViewer();
  readerState('<span class="mono" style="color:var(--muted);font-size:12px">▸ opening the pdf…</span>');
  let lib;
  try {
    lib = await ensurePdfjs();
  } catch {
    readerState('<span class="big">The PDF engine failed to load.</span>' +
      "<p>/static/vendor/pdfjs/ is missing or broken. The library and chat still work.</p>");
    return;
  }
  let doc;
  try {
    doc = await lib.getDocument({ url: "/papers/" + encodeURIComponent(paperId) + "/pdf" }).promise;
  } catch (e) {
    if (focusedId !== paperId) return;
    showNoPdfState(paperId, e);
    return;
  }
  if (focusedId !== paperId) { doc.destroy().catch(() => {}); return; }

  pdfDoc = doc;
  pdfPaperId = paperId;
  const page1 = await doc.getPage(1);
  const vp1 = page1.getViewport({ scale: 1 });
  baseWidth = vp1.width;
  baseHeight = vp1.height;
  fitMode = true;
  currentScale = fitScale();

  readerState("");
  $("zoom-tools").hidden = false;
  const ind = $("page-ind");
  ind.hidden = false;
  ind.textContent = "p. 1 / " + doc.numPages;

  buildPages();
}

function showNoPdfState(paperId, err) {
  const missing = err && (err.status === 404 || /missing/i.test(String(err && err.name)) ||
    /404|missing|unexpected server response/i.test(String(err && err.message)));
  const node = readerState(
    '<span class="big">' + (missing ? "No PDF stored for this paper." : "Could not open this PDF.") + "</span>" +
    "<p>" + (missing
      ? "The record is in the corpus, but there is no file to render. Upload the paper's PDF to read it here — it is ingested like any other upload."
      : esc((err && err.message) || "Unknown error") + "</p><p>You can retry, or upload a fresh copy.") +
    '</p><div class="actions"></div>'
  );
  const actions = node.querySelector(".actions");
  const uploadBtn = el('<button type="button" class="btn primary">Upload a PDF</button>');
  uploadBtn.addEventListener("click", () => $("read-file").click());
  actions.appendChild(uploadBtn);
  if (!missing) {
    const retry = el('<button type="button" class="btn ghost">Retry</button>');
    retry.addEventListener("click", () => loadPdf(paperId));
    actions.appendChild(retry);
  }
}

function fitScale() {
  const avail = Math.max(320, $("pdf-scroll").clientWidth - 48);
  return Math.min(2.4, Math.max(0.4, avail / baseWidth));
}

function buildPages() {
  const seq = ++renderSeq;
  cancelRenderTasks();
  const container = $("pdf-pages");
  container.innerHTML = "";
  pageWrappers = [];
  if (observer) observer.disconnect();
  observer = new IntersectionObserver(onIntersect, { root: $("pdf-scroll"), rootMargin: "600px 0px" });

  for (let n = 1; n <= pdfDoc.numPages; n++) {
    const w = el('<div class="pdf-page" data-page="' + n + '"><span class="page-no">' + n + "</span></div>");
    w.style.width = Math.round(baseWidth * currentScale) + "px";
    w.style.height = Math.round(baseHeight * currentScale) + "px";
    w.__page = n;
    w.__rendered = false;
    w.__seq = seq;
    container.appendChild(w);
    pageWrappers.push(w);
    observer.observe(w);
  }
}

function onIntersect(entries) {
  for (const entry of entries) {
    if (entry.isIntersecting) renderPage(entry.target);
  }
}

async function renderPage(wrapper) {
  if (wrapper.__rendered || !pdfDoc) return;
  wrapper.__rendered = true;
  const seq = wrapper.__seq;
  const n = wrapper.__page;
  let page;
  try { page = await pdfDoc.getPage(n); } catch { return; }
  if (seq !== renderSeq) return;

  const viewport = page.getViewport({ scale: currentScale });
  wrapper.style.width = Math.round(viewport.width) + "px";
  wrapper.style.height = Math.round(viewport.height) + "px";
  wrapper.style.setProperty("--scale-factor", String(viewport.scale));

  const canvas = document.createElement("canvas");
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.floor(viewport.width * ratio);
  canvas.height = Math.floor(viewport.height * ratio);
  canvas.style.width = Math.round(viewport.width) + "px";
  canvas.style.height = Math.round(viewport.height) + "px";
  const ctx = canvas.getContext("2d");

  const task = page.render({ canvasContext: ctx, viewport, transform: ratio !== 1 ? [ratio, 0, 0, ratio, 0, 0] : null });
  renderTasks.add(task);
  try {
    await task.promise;
  } catch {
    return; // cancelled (zoom churn) or failed — either way, drop this page
  } finally {
    renderTasks.delete(task);
  }
  if (seq !== renderSeq) return;
  wrapper.appendChild(canvas);

  // Text layer for selection.
  try {
    const textDiv = el('<div class="textLayer"></div>');
    const layer = new pdfjs.TextLayer({
      textContentSource: page.streamTextContent(),
      container: textDiv,
      viewport,
    });
    await layer.render();
    if (seq !== renderSeq) return;
    wrapper.appendChild(textDiv);
  } catch { /* selection unavailable; the page still renders */ }
}

function rescale(newScale, keepFit) {
  if (!pdfDoc) return;
  currentScale = Math.min(3, Math.max(0.3, newScale));
  fitMode = !!keepFit;
  const scrollEl = $("pdf-scroll");
  const anchor = currentPage();
  buildPages();
  const target = pageWrappers[anchor - 1];
  if (target) scrollEl.scrollTop = target.offsetTop - 18;
}

function currentPage() {
  const scrollEl = $("pdf-scroll");
  const y = scrollEl.scrollTop + scrollEl.clientHeight * 0.35;
  let cur = 1;
  for (const w of pageWrappers) {
    if (w.offsetTop <= y) cur = w.__page;
    else break;
  }
  return cur;
}

export function jumpToPage(n) {
  if (!pageWrappers.length) return;
  const w = pageWrappers[Math.min(Math.max(1, n), pageWrappers.length) - 1];
  w.scrollIntoView({ behavior: "smooth", block: "start" });
  w.classList.remove("flash");
  void w.offsetWidth;
  w.classList.add("flash");
}

// =====================================================================
// Chat
// =====================================================================

function stageStatus(wl, data) {
  const label = data.message || STAGE_LABELS[data.stage] || data.stage || "working";
  wl.status(label);
}

function passageDetail(items) {
  const box = el("<span></span>");
  for (const it of (items || []).slice(0, 6)) {
    const loc = "p. " + (it.page_start ?? "?") +
      (it.page_end && it.page_end !== it.page_start ? "–" + it.page_end : "") +
      (it.section ? " · " + it.section : "");
    const row = el('<button type="button" class="passage-row"><span class="p-loc">' + esc(loc) + "</span>" +
      esc(String(it.snippet || "").slice(0, 160)) + "</button>");
    row.addEventListener("click", () => { if (it.page_start) jumpToPage(it.page_start); });
    box.appendChild(row);
  }
  return box;
}

function corpusDetail(items) {
  const box = el("<span></span>");
  for (const it of (items || []).slice(0, 5)) {
    const card = el(
      '<span class="corpus-card"><span class="cc-title">' + esc(it.title || it.paper_id) + "</span>" +
      '<span class="cc-sub">' +
      esc([authorsLine(it.authors, 2), it.year].filter(Boolean).join(" · ")) +
      (typeof it.score === "number" ? ' · <span class="mono">' + it.score.toFixed(3) + "</span>" : "") +
      "</span></span>"
    );
    const open = el('<button type="button" class="cc-open">Open in reader</button>');
    open.addEventListener("click", () => requestFocus(it.paper_id));
    card.appendChild(open);
    box.appendChild(card);
  }
  return box;
}

function renderChatAnswer(turn, data) {
  const citations = data.citations || [];
  const byMarker = new Map(citations.map((c) => [c.marker, c]));
  const ans = el('<div class="turn-a"></div>');
  ans.innerHTML = renderMarkdown(data.text, { validMarker: (m) => byMarker.has(m) });
  ans.querySelectorAll(".cite[data-marker]").forEach((chip) => {
    const cit = byMarker.get(chip.dataset.marker);
    if (!cit) return;
    const inPaper = !cit.paper_id || cit.paper_id === pdfPaperId;
    if (!inPaper) chip.classList.add("xref");
    if (cit.quote) chip.title = "“" + cit.quote + "”";
    chip.addEventListener("click", () => {
      if (inPaper && cit.page_start) jumpToPage(cit.page_start);
      else if (!inPaper) openPaperDrawer(cit.paper_id);
    });
  });
  turn.appendChild(ans);
}

function chatError(turn, message, onRetry) {
  const box = el('<div class="turn-err">' + esc(message) +
    '<br><button type="button" class="retry">Try again</button></div>');
  box.querySelector(".retry").addEventListener("click", () => { box.remove(); onRetry(); });
  turn.appendChild(box);
}

function friendlyStreamError(e) {
  if (e instanceof ApiError && e.status === 404) {
    return "Chat isn't available on this server yet — the /chat/stream endpoint hasn't been deployed. The reader and library still work.";
  }
  if (e && e.name === "AbortError") return "Stopped.";
  return "The stream broke: " + ((e && e.message) || "unknown error");
}

async function runChatTurn(paperId, turn) {
  const st = chatState(paperId);
  const log = $("chat-log");
  const wl = new Worklog(turn);
  st.streaming = true;
  st.controller = new AbortController();
  $("chat-send").disabled = true;

  let answered = false;
  let streamError = null;

  try {
    await sseStream(
      "/chat/stream",
      { paper_id: paperId, messages: st.messages, top_k: 8 },
      (event, data) => {
        if (event === "status") stageStatus(wl, data);
        else if (event === "tool_start") {
          wl.status((data.tool === "search_corpus" ? "searching the corpus for " : "searching this paper for ") +
            "“" + (data.query || "") + "”");
        } else if (event === "tool_result") {
          const n = (data.items || []).length;
          const summary = data.summary ||
            (data.tool === "search_corpus"
              ? "searched the corpus for “" + (data.query || "") + "” — " + n + " papers"
              : "searched this paper for “" + (data.query || "") + "” — " + n + " passages");
          wl.step(summary, data.tool === "search_corpus" ? corpusDetail(data.items) : passageDetail(data.items));
        } else if (event === "answer") {
          if (typeof data.text !== "string") {
            // Malformed payload (api.js degrades unparseable JSON to {raw});
            // never present it as an empty successful answer.
            streamError = new Error("The server sent a malformed answer payload.");
          } else {
            answered = true;
            st.messages.push({ role: "assistant", content: data.text });
            renderChatAnswer(turn, data);
            log.scrollTop = log.scrollHeight;
          }
        } else if (event === "error") {
          streamError = new Error(data.message || "The server reported an error.");
        }
      },
      st.controller.signal
    );
  } catch (e) {
    streamError = e;
  }

  st.streaming = false;
  st.controller = null;
  $("chat-send").disabled = false;

  if (answered && !streamError) {
    wl.done();
  } else {
    wl.fail();
    const msg = streamError ? friendlyStreamError(streamError)
      : "The stream ended without an answer.";
    if (!(streamError && streamError.name === "AbortError")) {
      chatError(turn, msg, () => runChatTurn(paperId, turn));
    }
  }
  log.scrollTop = log.scrollHeight;
}

function sendChat() {
  const input = $("chat-input");
  const text = input.value.trim();
  if (!text || !focusedId) return;
  const st = chatState(focusedId);
  if (st.streaming) {
    toast("An answer is still streaming — wait for it to finish.");
    return;
  }

  const empty = st.dom.querySelector(".chat-empty");
  if (empty) empty.remove();

  st.messages.push({ role: "user", content: text });
  const turn = el('<div class="turn"><div class="turn-q">' + esc(text) + "</div></div>");
  st.dom.appendChild(turn);
  input.value = "";
  autosize(input);
  $("chat-clear").hidden = false;
  $("chat-log").scrollTop = $("chat-log").scrollHeight;
  runChatTurn(focusedId, turn);
}

function autosize(ta) {
  ta.style.height = "auto";
  ta.style.height = Math.min(120, ta.scrollHeight) + "px";
}

// =====================================================================
// Overlays (narrow widths)
// =====================================================================

function toggleOverlay(id, btnId) {
  const pane = $(id);
  const open = !pane.classList.contains("open");
  closeOverlays();
  if (open) {
    pane.classList.add("open");
    $(btnId).setAttribute("aria-expanded", "true");
    scrim.push(() => closeOverlays());
  }
}

// Closes any open narrow-width overlay and pops the scrim entry it pushed —
// so callers (focusPaper, the scrim itself) can't leave a stuck scrim.
function closeOverlays() {
  let closed = false;
  for (const [id, btn] of [["library", "lib-toggle"], ["chat", "chat-toggle"]]) {
    const pane = $(id);
    if (pane.classList.contains("open")) {
      pane.classList.remove("open");
      $(btn).setAttribute("aria-expanded", "false");
      closed = true;
    }
  }
  if (closed) scrim.pop();
}

export function overlaysOpen() {
  return $("library").classList.contains("open") || $("chat").classList.contains("open");
}
export { closeOverlays };

// =====================================================================
// Init / activate
// =====================================================================

export function openPaper(paperId) {
  requestFocus(paperId);
}

export function init() {
  $("lib-search").addEventListener("input", debounce(() => loadLibrary($("lib-search").value.trim()), 220));

  wireDropzone($("read-drop"), $("read-file"), $("read-upload-status"), (data) => {
    forgetHead("/papers/" + encodeURIComponent(data.paper_id) + "/pdf");
    libraryLoaded = true;
    loadLibrary($("lib-search").value.trim());
    // Route through requestFocus so an in-flight chat stream is confirmed or
    // aborted, never orphaned. Same-paper uploads just reload the fresh PDF.
    if (data.paper_id === focusedId) loadPdf(data.paper_id);
    else requestFocus(data.paper_id);
  });

  $("chat-form").addEventListener("submit", (e) => { e.preventDefault(); sendChat(); });
  $("chat-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendChat(); }
  });
  $("chat-input").addEventListener("input", (e) => autosize(e.target));
  $("chat-clear").addEventListener("click", () => {
    if (!focusedId) return;
    const st = chats.get(focusedId);
    if (st && st.streaming) { toast("Wait for the current answer to finish."); return; }
    chats.delete(focusedId);
    swapChat(focusedId);
  });

  $("zoom-in").addEventListener("click", () => rescale(currentScale * 1.2, false));
  $("zoom-out").addEventListener("click", () => rescale(currentScale / 1.2, false));
  $("zoom-fit").addEventListener("click", () => rescale(fitScale(), true));
  window.addEventListener("resize", debounce(() => {
    if (pdfDoc && fitMode && !$("view-read").hidden) rescale(fitScale(), true);
  }, 250));

  $("pdf-scroll").addEventListener("scroll", debounce(() => {
    if (pdfDoc) $("page-ind").textContent = "p. " + currentPage() + " / " + pdfDoc.numPages;
  }, 80));

  // Library toggle: overlay at narrow widths, collapse-in-place at wide.
  const narrowMq = window.matchMedia("(max-width: 1099px)");
  $("lib-toggle").addEventListener("click", () => {
    if (narrowMq.matches) { toggleOverlay("library", "lib-toggle"); return; }
    const collapsed = $("view-read").classList.toggle("lib-collapsed");
    $("lib-toggle").setAttribute("aria-expanded", String(!collapsed));
    if (pdfDoc && fitMode) rescale(fitScale(), true);
  });
  const syncLibToggle = () => {
    $("lib-toggle").setAttribute("aria-expanded", String(narrowMq.matches
      ? $("library").classList.contains("open")
      : !$("view-read").classList.contains("lib-collapsed")));
  };
  syncLibToggle();
  narrowMq.addEventListener("change", syncLibToggle);
  $("chat-toggle").addEventListener("click", () => toggleOverlay("chat", "chat-toggle"));

  on("open-reader", (paperId) => requestFocus(paperId));
}

export async function activate() {
  if (libraryLoaded) return;
  libraryLoaded = true;
  const list = $("lib-list");
  list.innerHTML = "";
  list.appendChild(el('<div class="lib-empty"><span class="spinner"></span>Opening the library…</div>'));
  const token = ++libToken;
  let papers = [];
  try {
    papers = (await api("/papers?limit=50")) || [];
  } catch (e) {
    if (token !== libToken) return;
    list.innerHTML = "";
    list.appendChild(el('<div class="lib-empty">Could not load the library. ' + esc(e.message) + "</div>"));
    return;
  }
  if (token === libToken) renderLibrary(papers);

  let remembered = null;
  try { remembered = localStorage.getItem("sciquery.read.paper"); } catch { /* ignore */ }
  const initial = papers.find((p) => p.paper_id === remembered) || papers[0];
  if (initial) focusPaper(initial.paper_id, initial);
  else {
    readerState('<span class="big">Nothing to read yet.</span>' +
      "<p>Add a PDF from the library panel, or grow the corpus from the Ask view.</p>");
  }
}
