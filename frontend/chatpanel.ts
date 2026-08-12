// The streaming chat panel, shared by both scopes it can be pointed at: one
// paper (the Read view's side panel) or the whole corpus (the Ask view's Chat
// mode). Everything below is scope-agnostic — where a citation goes, what the
// empty transcript says, and whether the stateless fallback exists are the
// caller's business, handed in as config.
//
// Two invariants the panel is built around. The stored transcript is the truth
// for rendering: a turn only exists on screen because the DB says it happened,
// and the [S#] markers it carries are never renumbered client-side. The pi
// session is the truth for the model's context, which the panel never touches —
// it posts a conversation id and a message, and lets the server remember.

import { ApiError, api, sseStream } from "./api.js";
import { $, authorsLine, el, esc, toast } from "./dom.js";
import { renderMarkdown } from "./md.js";
import { errorMessage, parsePaper, record } from "./parse.js";
import type { JsonValue, PaperSummary } from "./types.js";
import { Worklog } from "./worklog.js";

export interface Citation {
  marker?: string;
  source_id?: string;
  chunk_id?: string;
  paper_id?: string;
  page_start?: number;
  page_end?: number;
  section?: string;
  quote?: string;
  text?: string;
  snippet?: string;
}
interface CorpusItem extends PaperSummary {
  score?: number;
}
interface StoredStep {
  type: "tool_start" | "tool_result" | string;
  tool?: string;
  query?: string;
  summary?: string;
}
interface StoredMessage {
  role: "user" | "assistant";
  text: string;
  sources?: Citation[];
  steps_summary?: StoredStep[];
}
interface ChatMessage {
  role: "user" | "assistant";
  content: string;
}
export interface Conversation {
  id: string;
  paper_id: string | null;
  // The 2-3 papers a comparison conversation is pinned to; null otherwise.
  paper_ids: string[] | null;
  title: string | null;
  updated_at: string;
}
interface ChatState {
  messages: ChatMessage[];
  dom: HTMLDivElement;
  streaming: boolean;
  controller: AbortController | null;
  conversationId: string | null;
  conversations: Conversation[];
  hydrated: boolean;
  hydration: Promise<void> | null;
}
interface ChatTurn extends HTMLDivElement {
  __conv?: string | null;
  __msg?: string;
  __retried?: boolean;
}
interface SseData {
  stage?: string;
  message?: string;
  tool?: string;
  query?: string;
  summary?: string;
  text?: string;
  items?: Array<Citation | CorpusItem>;
  citations?: Citation[];
  sources?: Citation[];
}

export interface ChatPanelIds {
  log: string;
  form: string;
  input: string;
  send: string;
  clear: string;
  history: string;
  historyMenu: string;
  historyWrap: string;
}
export interface ChatPanelConfig {
  ids: ChatPanelIds;
  // Inner markup of the .chat-empty state — the panel's one line of scope copy.
  // A function where the copy names the scope (a comparison names its papers).
  emptyHtml: string | ((key: string) => string);
  // The conversation scope for a panel key. null means corpus-wide.
  paperIdFor: (key: string) => string | null;
  // The papers a comparison scope is pinned to, if this key is one. Returning
  // 2-3 ids makes the scope's conversations comparisons rather than corpus-wide.
  paperIdsFor?: (key: string) => string[] | null;
  // "New" pressed in this scope. Return true to take it over — a comparison
  // scope leaves the comparison instead of starting another one.
  onNew?: (key: string) => boolean;
  // Older backends (and non-pi providers) can still answer the stateless
  // {paper_id, messages[]} form. Corpus-wide chat has no such form.
  statelessFallback: boolean;
  turnContextFor?: (key: string) => Record<string, JsonValue>;
  // What a non-search_corpus tool call is doing, in this scope's words.
  localToolLabel: string;
  // Does this citation point inside the surface the reader is already looking at?
  isLocal: (citation: Citation) => boolean;
  // Follow a citation chip in a settled answer.
  openCitation: (citation: Citation) => void;
  // Follow a retrieved passage listed in the worklog.
  openPassage: (citation: Citation) => void;
  // Open a paper named by a corpus search result.
  openPaper: (paperId: string) => void;
}

const STAGE_LABELS = {
  thinking: "thinking",
  searching_paper: "searching this paper",
  searching_corpus: "searching the corpus",
  drafting: "drafting",
};

// Tri-state feature flag for persistent conversations, shared by every panel
// because it describes the server, not the scope: null = unknown, true =
// supported, false = fall back to the stateless form where one exists.
let persistent: boolean | null = null;

// ---------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------
function parseConversation(value: unknown): Conversation | null {
  const item = record(value);
  return item && typeof item.id === "string"
    ? {
        id: item.id,
        paper_id: typeof item.paper_id === "string" ? item.paper_id : null,
        paper_ids: Array.isArray(item.paper_ids)
          ? item.paper_ids.filter((id): id is string => typeof id === "string")
          : null,
        title: typeof item.title === "string" ? item.title : null,
        updated_at: typeof item.updated_at === "string" ? item.updated_at : "",
      }
    : null;
}
function parseConversations(value: unknown): Conversation[] {
  return Array.isArray(value) ? value.map(parseConversation).filter((v): v is Conversation => v !== null) : [];
}
function parseCitation(value: unknown): Citation | null {
  const item = record(value);
  if (!item) return null;
  const citation: Citation = {};
  for (const key of ["marker", "source_id", "chunk_id", "paper_id", "section", "quote", "text", "snippet"] as const)
    if (typeof item[key] === "string") citation[key] = item[key];
  for (const key of ["page_start", "page_end"] as const) if (typeof item[key] === "number") citation[key] = item[key];
  return citation;
}
function parseStoredMessages(value: unknown): StoredMessage[] {
  if (!Array.isArray(value)) return [];
  const messages: StoredMessage[] = [];
  for (const raw of value) {
    const item = record(raw);
    if (!item || (item.role !== "user" && item.role !== "assistant") || typeof item.text !== "string") continue;
    const sources = Array.isArray(item.sources)
      ? item.sources.map(parseCitation).filter((v): v is Citation => v !== null)
      : undefined;
    const steps_summary = Array.isArray(item.steps_summary)
      ? item.steps_summary.flatMap((step) => {
          const s = record(step);
          if (!s || typeof s.type !== "string") return [];
          return [
            {
              type: s.type,
              tool: typeof s.tool === "string" ? s.tool : undefined,
              query: typeof s.query === "string" ? s.query : undefined,
              summary: typeof s.summary === "string" ? s.summary : undefined,
            },
          ];
        })
      : undefined;
    messages.push({ role: item.role, text: item.text, sources, steps_summary });
  }
  return messages;
}
function parseSseData(value: unknown): SseData {
  const item = record(value);
  if (!item) return {};
  const data: SseData = {};
  for (const key of ["stage", "message", "tool", "query", "summary", "text"] as const)
    if (typeof item[key] === "string") data[key] = item[key];
  if (Array.isArray(item.items))
    data.items = item.items.flatMap((raw) => {
      const paper = parsePaper(raw);
      if (paper) {
        const r = record(raw);
        return [{ ...paper, score: typeof r?.score === "number" ? r.score : undefined }];
      }
      const citation = parseCitation(raw);
      return citation ? [citation] : [];
    });
  for (const key of ["citations", "sources"] as const)
    if (Array.isArray(item[key])) data[key] = item[key].map(parseCitation).filter((v): v is Citation => v !== null);
  return data;
}
function parseCreatedConversation(value: unknown): { id: string } {
  const item = record(value);
  if (!item || typeof item.id !== "string") throw new Error("The server returned an invalid conversation.");
  return { id: item.id };
}

// ---------------------------------------------------------------------
// Scope-free rendering helpers
// ---------------------------------------------------------------------
// Relative, human date for the history menu.
export function relTime(iso?: string): string {
  if (!iso) return "";
  const t = new Date(iso).getTime();
  if (Number.isNaN(t)) return "";
  const s = Math.max(0, (Date.now() - t) / 1000);
  if (s < 60) return "just now";
  const m = Math.floor(s / 60);
  if (m < 60) return m + " min ago";
  const h = Math.floor(m / 60);
  if (h < 24) return h + " h ago";
  const d = Math.floor(h / 24);
  if (d < 7) return d + " d ago";
  const w = Math.floor(d / 7);
  if (w < 5) return w + " w ago";
  const mo = Math.floor(d / 30);
  if (mo < 12) return mo + " mo ago";
  return Math.floor(d / 365) + " y ago";
}
// A detached transcript never passed through app.ts's markSettled, so
// re-attaching it would replay every turn's entrance animation at once. Turns
// that were already produced are settled before they go back on screen.
function markTurnsSettled(dom: HTMLElement): void {
  dom.querySelectorAll<HTMLElement>(".turn").forEach((turn) => {
    turn.classList.add("settled");
  });
}
// Extract the `[S#]` citation markers referenced in a chat answer's text.
function markerSet(text: string): Set<string> {
  return new Set(
    Array.from(text.matchAll(/\[(S\d+)\]/g), (m) => m[1]).filter((marker): marker is string => marker !== undefined),
  );
}
// Filter citation/source items down to those whose marker (or legacy
// source_id) key is actually referenced by `text`'s [S#] markers. Markers are
// the server's; nothing here renumbers them.
function citationsFor(text: string, items: Citation[] = []): Citation[] {
  const markers = markerSet(text);
  return items.filter((c) => {
    const marker = c.marker || c.source_id;
    return marker !== undefined && markers.has(marker);
  });
}
// A stored assistant message keeps `sources` (each with a `source_id`
// marker); reshape them into the citation form renderAnswer expects.
function citationsFromSources(sources: Citation[] | undefined, text: string): Citation[] {
  if (!Array.isArray(sources)) return [];
  return citationsFor(text, sources).map((s) => ({
    marker: s.marker || s.source_id,
    chunk_id: s.chunk_id,
    paper_id: s.paper_id,
    page_start: s.page_start,
    page_end: s.page_end,
    quote: s.quote || (s.text ? String(s.text).slice(0, 200) : undefined),
  }));
}
function chatError(turn: ChatTurn, message: string, onRetry: () => void): void {
  const box = el(
    '<div class="turn-err">' + esc(message) + '<br><button type="button" class="retry">Try again</button></div>',
  );
  box.querySelector<HTMLElement>(".retry")?.addEventListener("click", () => {
    box.remove();
    onRetry();
  });
  turn.appendChild(box);
}
function friendlyStreamError(e: unknown): string {
  if (e instanceof ApiError && e.status === 404) {
    return "Chat isn't available on this server yet — the /chat/stream endpoint hasn't been deployed. The reader and library still work.";
  }
  if (e instanceof DOMException && e.name === "AbortError") return "Stopped.";
  return "The stream broke: " + errorMessage(e);
}
function stageStatus(wl: Worklog, data: SseData): void {
  const knownStage =
    data.stage && data.stage in STAGE_LABELS ? STAGE_LABELS[data.stage as keyof typeof STAGE_LABELS] : undefined;
  wl.status(data.message || knownStage || data.stage || "working");
}
// Render a stored steps_summary as the quiet, collapsed marginalia a finished
// live worklog leaves behind.
function renderStoredSteps(turn: ChatTurn, corpusLabel: string, localLabel: string, steps: StoredStep[] = []): void {
  const rows = [];
  let pending = null;
  for (const s of steps || []) {
    if (!s) continue;
    if (s.type === "tool_start") pending = { tool: s.tool, query: s.query, summary: null };
    else if (s.type === "tool_result") {
      rows.push({ tool: s.tool || (pending && pending.tool), query: pending && pending.query, summary: s.summary });
      pending = null;
    }
  }
  if (!rows.length) {
    for (const s of steps || []) if (s && s.type === "tool_start") rows.push({ tool: s.tool, query: s.query });
  }
  const n = rows.length;
  if (!n) return;
  const wrap = el('<div class="worklog"></div>');
  const det = el(
    '<details class="marginalia"><summary>§ ' +
      n +
      " step" +
      (n === 1 ? "" : "s") +
      '</summary><div class="marginalia-steps"></div></details>',
  );
  const stepsEl = det.querySelector<HTMLElement>(".marginalia-steps");
  if (!stepsEl) return;
  for (const r of rows) {
    const label =
      r.summary ||
      STATIC_TOOL_LABELS[r.tool || ""] ||
      (r.query
        ? (r.tool === "search_corpus" ? corpusLabel : r.tool === "web_search" ? WEB_SEARCH_TOOL_LABEL : localLabel) +
          "“" +
          r.query +
          "”"
        : (r.tool || "tool") + " completed");
    stepsEl.appendChild(el('<div class="marginalia-step">▸ ' + esc(label) + "</div>"));
  }
  wrap.appendChild(det);
  turn.appendChild(wrap);
}
// Empty stored messages (a turn the model never answered) are dropped: the
// stateless endpoint rejects blank content, so replaying them would 422.
function statelessFrom(messages: StoredMessage[]): ChatMessage[] {
  return (messages || []).filter((m) => m.text.trim()).map((m) => ({ role: m.role, content: m.text }));
}
function autosize(ta: HTMLTextAreaElement): void {
  ta.style.height = "auto";
  ta.style.height = Math.min(120, ta.scrollHeight) + "px";
}

const CORPUS_TOOL_LABEL = "searching the corpus for ";
const WEB_SEARCH_TOOL_LABEL = "searching the web for ";
const WEB_READ_TOOL_LABEL = "reading a web page";
// Tools whose worklog label is a fixed string rather than a query-driven
// "searching for “...”" line — checked before the query-based labels below.
const STATIC_TOOL_LABELS: Record<string, string> = {
  fetch_content: WEB_READ_TOOL_LABEL,
  get_search_content: WEB_READ_TOOL_LABEL,
  source_check: WEB_READ_TOOL_LABEL,
  read_section: "reading a section of this paper",
  read_page: "reading this page",
  view_page: "looking at a page of this paper",
};

// ---------------------------------------------------------------------
// The panel
// ---------------------------------------------------------------------
export class ChatPanel {
  private readonly config: ChatPanelConfig;
  // One transcript per scope key. The Read view keys by paper so switching
  // papers is a swap, not a reload; the Ask view has the single corpus key.
  private readonly chats = new Map<string, ChatState>();
  private active: string | null = null;

  constructor(config: ChatPanelConfig) {
    this.config = config;
  }

  get activeKey(): string | null {
    return this.active;
  }

  private id<T extends HTMLElement = HTMLElement>(name: keyof ChatPanelIds): T {
    return $<T>(this.config.ids[name]);
  }

  private emptyState(key: string): HTMLDivElement {
    const html = typeof this.config.emptyHtml === "function" ? this.config.emptyHtml(key) : this.config.emptyHtml;
    return el<HTMLDivElement>('<div class="chat-empty">' + html + "</div>");
  }

  private state(key: string): ChatState {
    let st = this.chats.get(key);
    if (!st) {
      const dom = el<HTMLDivElement>('<div class="chat-turns"></div>');
      dom.appendChild(this.emptyState(key));
      st = {
        messages: [], // only maintained on the stateless code path
        dom,
        streaming: false,
        controller: null,
        conversationId: null, // active persistent conversation, if any
        conversations: [], // this scope's conversations, newest first
        hydrated: false,
        hydration: null,
      };
      this.chats.set(key, st);
    }
    return st;
  }

  private resetDom(key: string, st: ChatState): void {
    st.dom.replaceChildren(this.emptyState(key));
  }

  // Put a scope's transcript on screen. Idempotent, so a view can call it on
  // every activation.
  show(key: string): void {
    const log = this.id("log");
    const st = this.state(key);
    this.active = key;
    this.closeHistoryMenu();
    markTurnsSettled(st.dom);
    log.replaceChildren(st.dom);
    this.updateHeader(key);
    this.setSendMode(key, st, st.streaming);
    log.scrollTop = log.scrollHeight;
  }

  // Drop a scope entirely — the Read view calls this when a paper is deleted.
  // A stream still running against a conversation whose paper is gone is nobody's
  // answer, so it is stopped the way the Stop button stops one: the turn settles
  // into the transcript on its way out, and the send control is handed back while
  // this scope still owns it.
  forget(key: string): void {
    const st = this.chats.get(key);
    this.abortStream(key);
    if (this.active === key) {
      if (st) this.setSendMode(key, st, false);
      this.active = null;
    }
    this.chats.delete(key);
  }

  // Abort a live stream for a scope. Returns whether there was one to stop.
  abortStream(key: string): boolean {
    const st = this.chats.get(key);
    if (!st?.streaming || !st.controller) return false;
    st.controller.abort();
    return true;
  }

  // Reflect the scope's state in the panel header: the "New" button only
  // matters when there is something to clear, the history menu only when
  // there are past conversations.
  private updateHeader(key: string): void {
    const st = this.chats.get(key);
    this.id("clear").hidden = !(st && st.dom.querySelector(".turn"));
    this.id("history").hidden = ((st && st.conversations) || []).length === 0;
  }

  // -------------------------------------------------------------------
  // Worklog detail
  // -------------------------------------------------------------------
  private passageDetail(items: Array<Citation | CorpusItem> = []): HTMLElement {
    const box = el("<span></span>");
    for (const it of items.filter((item): item is Citation => !("title" in item)).slice(0, 6)) {
      const loc =
        "p. " +
        (it.page_start ?? "?") +
        (it.page_end && it.page_end !== it.page_start ? "–" + it.page_end : "") +
        (it.section ? " · " + it.section : "");
      const row = el(
        '<button type="button" class="passage-row"><span class="p-loc">' +
          esc(loc) +
          "</span>" +
          esc(String(it.snippet || "").slice(0, 160)) +
          "</button>",
      );
      row.addEventListener("click", () => this.config.openPassage(it));
      box.appendChild(row);
    }
    return box;
  }

  private corpusDetail(items: Array<Citation | CorpusItem> = []): HTMLElement {
    const box = el("<span></span>");
    for (const it of items.filter((item): item is CorpusItem => "title" in item).slice(0, 5)) {
      const card = el(
        '<span class="corpus-card"><span class="cc-title">' +
          esc(it.title || it.paper_id) +
          "</span>" +
          '<span class="cc-sub">' +
          esc([authorsLine(it.authors, 2), it.year].filter(Boolean).join(" · ")) +
          (typeof it.score === "number" ? ' · <span class="mono">' + it.score.toFixed(3) + "</span>" : "") +
          "</span></span>",
      );
      const open = el('<button type="button" class="cc-open">Open in reader</button>');
      open.addEventListener("click", () => this.config.openPaper(it.paper_id));
      card.appendChild(open);
      box.appendChild(card);
    }
    return box;
  }

  // `target` lets a finished answer replace the live streaming element in place,
  // so the citation-resolved render settles into the text the reader is already
  // looking at instead of tearing it down and appending a fresh copy.
  private renderAnswer(
    turn: ChatTurn,
    data: { text: string; citations?: Citation[]; sources?: Citation[] },
    target?: HTMLDivElement | null,
  ): void {
    const citations = citationsFor(data.text, data.citations || data.sources);
    const byMarker = new Map(
      citations.flatMap((c) => {
        const marker = c.marker || c.source_id;
        return marker ? [[marker, c] as const] : [];
      }),
    );
    const ans = target || el<HTMLDivElement>('<div class="turn-a"></div>');
    ans.classList.remove("streaming");
    ans.innerHTML = renderMarkdown(data.text, { validMarker: (marker: string) => byMarker.has(marker) });
    ans.querySelectorAll<HTMLElement>(".cite[data-marker]").forEach((chip) => {
      const marker = chip.dataset.marker;
      const cit = marker ? byMarker.get(marker) : undefined;
      if (!cit) return;
      if (!this.config.isLocal(cit)) chip.classList.add("xref");
      if (cit.quote) chip.title = "“" + cit.quote + "”";
      chip.addEventListener("click", () => this.config.openCitation(cit));
    });
    if (!target) turn.appendChild(ans);
  }

  // -------------------------------------------------------------------
  // Transcript
  // -------------------------------------------------------------------
  // A question with no answer under it: the model returned nothing and the turn
  // was persisted anyway, or the reader left the scope before it could be sent.
  // Either way it gets the same inline affordance the live path uses rather than
  // dangling silently.
  private unansweredTurn(key: string, turn: ChatTurn, message = "No answer was recorded for this question."): void {
    turn.__conv = this.state(key).conversationId;
    chatError(turn, message, () => {
      // The server appends the retried question and its answer at the end of the
      // conversation, so the turn moves there too — otherwise a reload shows the
      // question twice, once in place and once where the answer landed.
      turn.parentElement?.appendChild(turn);
      void this.runTurn(key, turn);
    });
  }

  // Rebuild the panel from a stored transcript (ordered user/assistant messages).
  private renderTranscript(key: string, messages: StoredMessage[]): void {
    const st = this.state(key);
    st.dom.innerHTML = "";
    if (!messages || !messages.length) {
      st.dom.appendChild(this.emptyState(key));
      return;
    }
    let turn: ChatTurn | null = null;
    for (const m of messages) {
      if (m.role === "user") {
        if (turn) this.unansweredTurn(key, turn); // the previous question never got a reply
        turn = el<ChatTurn>('<div class="turn"><div class="turn-q">' + esc(m.text) + "</div></div>");
        turn.__msg = m.text;
        st.dom.appendChild(turn);
      } else if (m.role === "assistant") {
        if (!turn) {
          turn = el<ChatTurn>('<div class="turn"></div>');
          st.dom.appendChild(turn);
        }
        if (Array.isArray(m.steps_summary) && m.steps_summary.length)
          renderStoredSteps(turn, CORPUS_TOOL_LABEL, this.config.localToolLabel, m.steps_summary);
        if (m.text.trim())
          this.renderAnswer(turn, { text: m.text, citations: citationsFromSources(m.sources, m.text) });
        else this.unansweredTurn(key, turn);
        turn = null;
      }
    }
    if (turn) this.unansweredTurn(key, turn);
    markTurnsSettled(st.dom); // a stored transcript is history, not an arrival
    if (this.active === key) {
      const log = this.id("log");
      log.scrollTop = log.scrollHeight;
    }
  }

  // -------------------------------------------------------------------
  // Persistent conversations
  // -------------------------------------------------------------------
  // Load the scope's most recent conversation and render its transcript. Runs
  // once per scope; silently disables persistence if the endpoints are absent.
  async hydrate(key: string): Promise<void> {
    if (persistent === false) return;
    const st = this.state(key);
    if (st.hydration) return st.hydration;
    if (st.hydrated) return;
    st.hydration = (async () => {
      st.hydrated = true;
      let convs: Conversation[];
      try {
        convs = parseConversations(await api<unknown>(this.conversationsPath(key)));
      } catch (e) {
        st.hydrated = false;
        if (e instanceof ApiError && e.status === 404) persistent = false;
        return;
      }
      persistent = true;
      st.conversations = convs;
      // Never clobber turns the user has already produced while we were fetching.
      const hasTurns = !!st.dom.querySelector(".turn");
      if (st.conversations.length && !hasTurns) {
        const latest = st.conversations[0];
        st.conversationId = latest.id;
        let messages: StoredMessage[] | null;
        try {
          messages = parseStoredMessages(
            await api<unknown>("/conversations/" + encodeURIComponent(latest.id) + "/messages"),
          );
        } catch {
          messages = null;
        }
        if (messages) {
          st.messages = statelessFrom(messages);
          this.renderTranscript(key, messages);
        }
      }
      if (this.active === key) this.updateHeader(key);
    })();
    try {
      await st.hydration;
    } finally {
      st.hydration = null;
    }
  }

  // An explicit (possibly empty) paper_id is what tells the server to filter:
  // omitting the parameter entirely would list every conversation there is.
  private conversationsPath(key: string): string {
    return "/conversations?paper_id=" + encodeURIComponent(this.config.paperIdFor(key) ?? "");
  }

  // POST /conversations and mirror the result into st (conversationId +
  // optimistic conversations entry). On 404 (older, non-persistent backend)
  // sets `persistent = false` and returns null instead of throwing; other
  // errors rethrow for the caller.
  private async createConversation(key: string, st: ChatState): Promise<string | null> {
    const paperId = this.config.paperIdFor(key);
    // A comparison declares its papers instead of a focused one; the server
    // rejects a body that names both.
    const paperIds = this.config.paperIdsFor?.(key) || null;
    try {
      const conv = parseCreatedConversation(
        await api<unknown>("/conversations", {
          method: "POST",
          body: paperIds ? { paper_ids: paperIds } : { paper_id: paperId },
        }),
      );
      persistent = true;
      st.conversationId = conv.id;
      st.conversations = [
        {
          id: conv.id,
          paper_id: paperIds ? null : paperId,
          paper_ids: paperIds,
          title: null,
          updated_at: new Date().toISOString(),
        },
        ...(st.conversations || []),
      ];
      return st.conversationId;
    } catch (e) {
      if (e instanceof ApiError && e.status === 404) {
        persistent = false;
        return null;
      }
      throw e;
    }
  }

  // Ensure the scope has a conversation to post into. Returns the conversation
  // id, or null when running in stateless fallback mode.
  private async ensureConversation(key: string): Promise<string | null> {
    if (persistent === false) return null;
    const st = this.state(key);
    if (st.hydration) await st.hydration;
    else if (!st.hydrated) await this.hydrate(key);
    if (persistent !== true) return null;
    if (st.conversationId) return st.conversationId;
    if (st.conversations && st.conversations.length) {
      st.conversationId = st.conversations[0].id;
      return st.conversationId;
    }
    try {
      return await this.createConversation(key, st);
    } catch {
      return null; // transient error — the stateless form still works on a pi backend
    }
  }

  // Open a scope on a conversation of its own, rather than letting it adopt
  // whichever conversation the scope's list already holds. A comparison scope is
  // opened this way: the conversation *is* the scope, so hydration must not
  // reach for the newest corpus one instead. Returns null when the server has no
  // persistent conversations to give.
  async startConversation(key: string): Promise<string | null> {
    const st = this.state(key);
    st.hydrated = true;
    st.conversationId = null;
    st.messages = [];
    this.resetDom(key, st);
    let convId: string | null = null;
    try {
      convId = await this.createConversation(key, st);
    } catch {
      convId = null;
    }
    if (this.active === key) this.updateHeader(key);
    return convId;
  }

  private async loadConversation(key: string, convId: string): Promise<void> {
    const st = this.state(key);
    if (st.streaming) {
      toast("Wait for the current answer to finish.");
      return;
    }
    let messages: StoredMessage[];
    try {
      messages = parseStoredMessages(await api<unknown>("/conversations/" + encodeURIComponent(convId) + "/messages"));
    } catch {
      toast("Could not open that conversation.");
      return;
    }
    if (this.active !== key) return;
    st.conversationId = convId;
    st.messages = statelessFrom(messages);
    this.renderTranscript(key, messages || []);
    this.updateHeader(key);
  }

  private async archiveConversation(key: string, convId: string): Promise<void> {
    const st = this.state(key);
    if (st.streaming) {
      toast("Wait for the current answer to finish.");
      return;
    }
    try {
      await api("/conversations/" + encodeURIComponent(convId), { method: "DELETE" });
    } catch {
      toast("Could not archive that conversation.");
      return;
    }
    st.conversations = (st.conversations || []).filter((c) => c.id !== convId);
    if (st.conversationId === convId) {
      if (st.conversations.length) await this.loadConversation(key, st.conversations[0].id);
      else {
        st.conversationId = null;
        st.messages = [];
        this.resetDom(key, st);
      }
    }
    this.renderHistoryMenu(key);
    this.updateHeader(key);
  }

  // ---------- history menu ----------
  private renderHistoryMenu(key: string): void {
    const st = this.state(key);
    const menu = this.id("historyMenu");
    menu.innerHTML = "";
    const convs = st.conversations || [];
    if (!convs.length) {
      menu.appendChild(el('<div class="empty">No past conversations.</div>'));
      return;
    }
    for (const c of convs) {
      const row = el('<div class="chat-hist-row"></div>');
      const open = el(
        '<button type="button" class="chat-hist-open" role="menuitem">' +
          '<span class="sg-title">' +
          esc(c.title || "New conversation") +
          "</span>" +
          '<span class="sg-sub">' +
          esc(relTime(c.updated_at)) +
          "</span></button>",
      );
      if (c.id === st.conversationId) open.classList.add("active");
      open.addEventListener("click", () => {
        this.closeHistoryMenu();
        void this.loadConversation(key, c.id);
      });
      const del = el(
        '<button type="button" class="chat-hist-del" title="Archive conversation" aria-label="Archive conversation">×</button>',
      );
      del.addEventListener("click", (e) => {
        e.stopPropagation();
        void this.archiveConversation(key, c.id);
      });
      row.appendChild(open);
      row.appendChild(del);
      menu.appendChild(row);
    }
  }

  private toggleHistoryMenu(): void {
    const menu = this.id("historyMenu");
    if (menu.hidden) {
      if (!this.active) return;
      this.renderHistoryMenu(this.active);
      menu.hidden = false;
      this.id("history").setAttribute("aria-expanded", "true");
    } else {
      this.closeHistoryMenu();
    }
  }

  private closeHistoryMenu(): void {
    this.id("historyMenu").hidden = true;
    this.id("history").setAttribute("aria-expanded", "false");
  }

  // The "New" button: start a fresh conversation for the active scope. The old
  // one stays in history. Falls back to an in-memory clear on older backends.
  private async startNewConversation(): Promise<void> {
    if (!this.active) return;
    const key = this.active;
    const st = this.state(key);
    if (st.streaming) {
      toast("Wait for the current answer to finish.");
      return;
    }
    // A comparison scope has nowhere to put a second conversation: "New" there
    // means leaving the comparison, which is the caller's business.
    if (this.config.onNew?.(key)) return;
    if (persistent === false) {
      st.messages = [];
      st.conversationId = null;
      this.resetDom(key, st);
      this.updateHeader(key);
      return;
    }
    try {
      await this.createConversation(key, st);
    } catch {
      toast("Could not start a new conversation.");
      return;
    }
    st.messages = [];
    if (!persistent) st.conversationId = null;
    if (this.active !== key) return;
    this.resetDom(key, st);
    this.updateHeader(key);
  }

  // -------------------------------------------------------------------
  // Streaming a turn
  // -------------------------------------------------------------------
  // The ask button doubles as the stop control while a stream is live. There is
  // one button and many scopes, so it only ever speaks for the active one: a turn
  // settling for a paper the reader has already left must not steal the Stop
  // control from the stream they are watching now. The key alone is not enough to
  // say that — a second comparison reuses the first one's key — so the caller's
  // state has to still be the one the key holds.
  private setSendMode(key: string, st: ChatState, streaming: boolean): void {
    if (key !== this.active || this.chats.get(key) !== st) return;
    const btn = this.id<HTMLButtonElement>("send");
    btn.disabled = false;
    btn.textContent = streaming ? "Stop" : "Ask";
    btn.classList.toggle("primary", !streaming);
    btn.classList.toggle("stop", streaming);
    btn.title = streaming ? "Stop generating" : "";
  }

  // Abort the live stream; runTurn settles whatever text already arrived.
  private stop(): void {
    const st = this.active ? this.chats.get(this.active) : null;
    st?.controller?.abort();
  }

  private turnBody(key: string, turn: ChatTurn, convId: string | null): JsonValue {
    const context = this.config.turnContextFor?.(key) ?? {};
    if (convId) return { conversation_id: convId, message: turn.__msg || "", ...context };
    return {
      paper_id: this.config.paperIdFor(key),
      messages: this.state(key).messages.map((message) => ({ role: message.role, content: message.content })),
      top_k: 8,
      ...context,
    };
  }

  private async runTurn(key: string, turn: ChatTurn): Promise<void> {
    const st = this.state(key);
    const convId = turn.__conv || null;
    // Corpus-wide chat exists only as a stored conversation: there is no
    // stateless shape for it, so say so rather than posting a body the server
    // will reject.
    if (!convId && !this.config.statelessFallback) {
      chatError(turn, "This server's chat provider does not support corpus-wide conversations.", () => {
        void this.ensureConversation(key).then((id) => {
          turn.__conv = id;
          return this.runTurn(key, turn);
        });
      });
      return;
    }
    const log = this.id("log");
    const wl = new Worklog(turn);
    st.streaming = true;
    st.controller = new AbortController();
    this.setSendMode(key, st, true);
    let answered = false;
    let streamError: unknown = null;
    let streamingAnswer: HTMLDivElement | null = null;
    // Deltas land far faster than the panel needs to repaint, so the raw markdown
    // accumulates in a buffer and the answer is re-rendered from it once per
    // frame. Re-rendering the whole buffer rather than appending text is what
    // lets a heading or list item take its shape the moment its line completes.
    let answerText = "";
    let paintPending = false;
    // Follow the newest text only while the reader is already at the bottom. If
    // they scrolled up to re-read something, streaming must not yank them back.
    const atBottom = (): boolean => log.scrollHeight - log.scrollTop - log.clientHeight < 40;
    const paintAnswer = (): void => {
      paintPending = false;
      if (!streamingAnswer) return;
      const follow = atBottom();
      streamingAnswer.innerHTML = renderMarkdown(answerText);
      if (follow) log.scrollTop = log.scrollHeight;
    };
    const schedulePaint = (): void => {
      if (paintPending) return;
      paintPending = true;
      requestAnimationFrame(paintAnswer);
    };
    try {
      await sseStream<unknown>(
        "/chat/stream",
        this.turnBody(key, turn, convId),
        (event, value) => {
          const data = parseSseData(value);
          if (event === "status") stageStatus(wl, data);
          else if (event === "tool_start") {
            wl.status(
              STATIC_TOOL_LABELS[data.tool || ""] ||
                (data.tool === "search_corpus"
                  ? CORPUS_TOOL_LABEL
                  : data.tool === "web_search"
                    ? WEB_SEARCH_TOOL_LABEL
                    : this.config.localToolLabel) +
                  "“" +
                  (data.query || "") +
                  "”",
            );
          } else if (event === "tool_result") {
            const n = (data.items || []).length;
            const summary =
              data.summary ||
              STATIC_TOOL_LABELS[data.tool || ""] ||
              (data.tool === "search_corpus"
                ? CORPUS_TOOL_LABEL + "“" + (data.query || "") + "” — " + n + " papers"
                : data.tool === "web_search"
                  ? WEB_SEARCH_TOOL_LABEL + "“" + (data.query || "") + "” — " + n + " results"
                  : this.config.localToolLabel + "“" + (data.query || "") + "” — " + n + " passages");
            wl.step(
              summary,
              data.tool === "search_corpus" ? this.corpusDetail(data.items) : this.passageDetail(data.items),
            );
          } else if (event === "answer_delta") {
            wl.status("drafting an answer");
            if (!streamingAnswer) {
              streamingAnswer = el<HTMLDivElement>('<div class="turn-a streaming"></div>');
              turn.appendChild(streamingAnswer);
            }
            answerText += data.text || "";
            schedulePaint();
          } else if (event === "answer") {
            if (typeof data.text !== "string") {
              // Malformed payload (api.js degrades unparseable JSON to {raw});
              // never present it as an empty successful answer.
              streamingAnswer?.remove();
              streamingAnswer = null;
              streamError = new Error("The server sent a malformed answer payload.");
            } else {
              // A final answer can arrive empty even though the stream closed
              // cleanly. Keep whatever the deltas already put on screen; if there
              // is nothing at all, leave `answered` false so the turn settles into
              // the inline error state below instead of an invisible bubble.
              const text = data.text.trim() ? data.text : answerText;
              if (!text.trim()) {
                streamingAnswer?.remove();
                streamingAnswer = null;
              } else {
                answered = true;
                if (!convId) st.messages.push({ role: "assistant", content: text });
                const follow = atBottom();
                // Settle the streamed text in place: same element, now re-rendered
                // with the citations resolved and its chips wired up.
                this.renderAnswer(turn, { text, citations: data.citations, sources: data.sources }, streamingAnswer);
                streamingAnswer = null;
                if (follow) log.scrollTop = log.scrollHeight;
              }
            }
          } else if (event === "error") {
            streamingAnswer?.remove();
            streamingAnswer = null;
            streamError = new Error(data.message || "The server reported an error.");
          }
        },
        st.controller.signal,
      );
    } catch (e) {
      streamError = e;
    }
    st.streaming = false;
    st.controller = null;
    // A stopped turn keeps whatever text arrived, but as settled prose: drop the
    // live class so its unresolved citation chips stop inviting a click.
    turn.querySelector(".turn-a.streaming")?.classList.remove("streaming");
    // The scope can be dropped and re-created under the same key while a turn is
    // in flight — every comparison is the "compare" key. This turn's transcript
    // is off screen for good then, and everything below (the send control, the
    // retries that reach for a conversation) would speak for whichever scope took
    // the key over.
    if (this.chats.get(key) !== st) {
      wl.destroy();
      return;
    }
    const followEnd = atBottom();
    this.setSendMode(key, st, false);
    if (answered && !streamError) {
      wl.done();
    } else if (
      convId &&
      !answered &&
      !turn.__retried &&
      streamError instanceof ApiError &&
      streamError.status === 404
    ) {
      // This conversation was archived or deleted in another tab. Create a fresh
      // one and retry once without disabling persistence globally.
      wl.destroy();
      turn.__retried = true;
      st.conversationId = null;
      st.conversations = (st.conversations || []).filter((c) => c.id !== convId);
      turn.__conv = await this.ensureConversation(key);
      return this.runTurn(key, turn);
    } else if (
      convId &&
      !answered &&
      !turn.__retried &&
      streamError instanceof ApiError &&
      streamError.status === 400 &&
      streamError.message.includes("Persistent conversations require pi chat")
    ) {
      wl.destroy();
      turn.__retried = true;
      persistent = false;
      turn.__conv = null;
      st.conversationId = null;
      return this.runTurn(key, turn);
    } else {
      wl.fail();
      // A stop that landed after some prose needs no notice — the text is the
      // receipt. Every other ending, including a stop that beat the first token,
      // must leave the question with a visible state and a way to retry.
      const aborted = streamError instanceof DOMException && streamError.name === "AbortError";
      if (!aborted || !turn.querySelector(".turn-a")) {
        const msg = streamError ? friendlyStreamError(streamError) : "The model returned no answer.";
        chatError(turn, msg, () => void this.runTurn(key, turn));
      }
    }
    if (followEnd) log.scrollTop = log.scrollHeight;
  }

  private async send(): Promise<void> {
    const input = this.id<HTMLTextAreaElement>("input");
    const text = input.value.trim();
    if (!text || !this.active) return;
    const key = this.active;
    const st = this.state(key);
    if (st.streaming) {
      toast("An answer is still streaming — wait for it to finish.");
      return;
    }
    st.streaming = true;
    st.dom.querySelector(".chat-empty")?.remove();
    st.messages.push({ role: "user", content: text });
    const turn = el<ChatTurn>('<div class="turn"><div class="turn-q">' + esc(text) + "</div></div>");
    turn.__msg = text;
    st.dom.appendChild(turn);
    input.value = "";
    autosize(input);
    this.id<HTMLButtonElement>("send").disabled = true;
    this.id("clear").hidden = false;
    const log = this.id("log");
    log.scrollTop = log.scrollHeight;
    try {
      turn.__conv = await this.ensureConversation(key);
      // Opening a conversation is a round trip, and the reader can leave inside
      // it. Streaming on would talk over whatever scope now holds the panel, so
      // the question stays where it was asked, marked as never sent — coming back
      // to the scope finds it with a Try again rather than dangling unanswered.
      if (this.active !== key) {
        if (this.chats.get(key) === st)
          this.unansweredTurn(key, turn, "This question was never sent — you left while the conversation was opening.");
        return;
      }
      this.updateHeader(key);
      await this.runTurn(key, turn);
    } finally {
      if (!st.controller) {
        st.streaming = false;
        this.setSendMode(key, st, false);
      }
    }
  }

  // -------------------------------------------------------------------
  init(): void {
    this.id("form").addEventListener("submit", (e) => {
      e.preventDefault();
      void this.send();
    });
    // In stop mode the click must not reach the form, or the submit handler would
    // toast "still streaming" at the very reader who just asked it to stop.
    this.id("send").addEventListener("click", (e) => {
      const st = this.active ? this.chats.get(this.active) : null;
      if (!st?.controller) return;
      e.preventDefault();
      this.stop();
    });
    const input = this.id("input");
    input.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && this.active && this.chats.get(this.active)?.controller) {
        e.preventDefault();
        this.stop();
        return;
      }
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        // Escape is the stop gesture; Enter mid-stream does nothing.
        if (this.active && this.chats.get(this.active)?.streaming) return;
        void this.send();
      }
    });
    input.addEventListener("input", (e) => {
      if (e.target instanceof HTMLTextAreaElement) autosize(e.target);
    });
    this.id("clear").addEventListener("click", () => void this.startNewConversation());
    this.id("history").addEventListener("click", (e) => {
      e.stopPropagation();
      this.toggleHistoryMenu();
    });
    document.addEventListener("click", (e) => {
      if (e.target instanceof Node && !this.id("historyMenu").hidden && !this.id("historyWrap").contains(e.target))
        this.closeHistoryMenu();
    });
  }
}
