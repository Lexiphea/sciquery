import { readFileSync } from "node:fs";
import { beforeEach, expect, it, vi } from "vitest";

// The Ask view's Chat mode: the shared chat panel pointed at the whole corpus
// instead of one paper. What makes it corpus-wide is a conversation with no
// paper behind it, so that is what these tests watch for on the wire.

const shell = readFileSync("src/sciquery/api/static/index.html", "utf8");
const encoder = new TextEncoder();

interface CorpusFixture {
  conversations?: Array<Record<string, unknown>>;
  messages?: Array<Record<string, unknown>>;
  // Answers /conversations with a 404, as a backend without persistent chat does.
  noConversations?: boolean;
  stream?: (send: (block: string) => void, close: () => void) => void;
}

let bodies: Array<{ path: string; body: unknown }> = [];

// Node owns a `localStorage` accessor on globalThis that stays undefined unless
// --localstorage-file is passed; see reader.test.ts for the full story.
function memoryStorage(): Storage {
  const entries = new Map<string, string>();
  return {
    get length() {
      return entries.size;
    },
    key: (index: number) => [...entries.keys()][index] ?? null,
    getItem: (key: string) => entries.get(key) ?? null,
    setItem: (key: string, value: string) => {
      entries.set(key, String(value));
    },
    removeItem: (key: string) => {
      entries.delete(key);
    },
    clear: () => {
      entries.clear();
    },
  };
}

function mockApi(fixture: CorpusFixture): void {
  vi.stubGlobal(
    "fetch",
    vi.fn((input, init?: RequestInit) => {
      const path = String(input);
      bodies.push({ path, body: init?.body ? JSON.parse(String(init.body)) : undefined });
      if (path.startsWith("/conversations?")) {
        if (fixture.noConversations) return Promise.resolve(Response.json({ detail: "Not found" }, { status: 404 }));
        return Promise.resolve(Response.json(fixture.conversations || []));
      }
      if (path === "/conversations" && init?.method === "POST")
        return Promise.resolve(Response.json({ id: "conv-c1" }));
      if (path.endsWith("/messages")) return Promise.resolve(Response.json(fixture.messages || []));
      if (path === "/chat/stream") {
        const body = new ReadableStream({
          start(controller) {
            fixture.stream?.(
              (block) => controller.enqueue(encoder.encode(block)),
              () => controller.close(),
            );
          },
        });
        return Promise.resolve(new Response(body));
      }
      return Promise.resolve(Response.json({}));
    }),
  );
}

beforeEach(() => {
  vi.resetModules();
  bodies = [];
  document.documentElement.innerHTML = shell;
  vi.stubGlobal("localStorage", memoryStorage());
  window.requestAnimationFrame = (callback) => window.setTimeout(() => callback(0), 0);
});

function $<T extends HTMLElement = HTMLElement>(selector: string): T {
  const node = document.querySelector<T>(selector);
  if (!node) throw new Error(`Corpus chat fixture is missing ${selector}`);
  return node;
}

async function openCorpusChat() {
  const ask = await import("../frontend/ask.js");
  ask.init();
  ask.activate();
  return ask;
}

function askCorpus(question: string): void {
  $<HTMLTextAreaElement>("#ask-chat-input").value = question;
  $<HTMLFormElement>("#ask-chat-form").dispatchEvent(new Event("submit", { cancelable: true }));
}

function sent(path: string): Array<unknown> {
  return bodies.filter((call) => call.path === path).map((call) => call.body);
}

it("opens a conversation with no paper and streams the answer into the transcript", async () => {
  mockApi({
    stream: (send, close) => {
      send('event: status\ndata: {"stage":"searching_corpus"}\n\n');
      send('event: tool_start\ndata: {"tool":"search_corpus","query":"graph retrieval"}\n\n');
      send('event: answer_delta\ndata: {"text":"Two lines of work "}\n\n');
      send('event: answer_delta\ndata: {"text":"disagree [S1]."}\n\n');
      send(
        'event: answer\ndata: {"text":"Two lines of work disagree [S1].",' +
          '"citations":[{"marker":"S1","paper_id":"paper-7","page_start":3}],"sources":[]}\n\n',
      );
      send("event: done\ndata: {}\n\n");
      close();
    },
  });
  await openCorpusChat();

  // Hydration asks for the corpus conversations specifically: an explicit but
  // empty paper_id is what tells the server "the ones with no paper".
  await vi.waitFor(() => expect(sent("/conversations?paper_id=").length).toBe(1));

  askCorpus("Where does the literature disagree?");

  await vi.waitFor(() => expect(sent("/conversations").length).toBe(1));
  expect(sent("/conversations")[0]).toEqual({ paper_id: null });

  await vi.waitFor(() => expect($("#ask-chat-log .turn-a").textContent).toContain("Two lines of work disagree"));
  // The turn is posted against the conversation, never as a paper-scoped body.
  expect(sent("/chat/stream")[0]).toEqual({
    conversation_id: "conv-c1",
    message: "Where does the literature disagree?",
  });
  expect($("#ask-chat-log .turn-q").textContent).toBe("Where does the literature disagree?");
  // Every corpus citation leaves the page you are on, so every chip is a blue
  // cross-reference, and the marker the server chose is the marker rendered.
  const chip = $("#ask-chat-log .cite");
  expect(chip.dataset.marker).toBe("S1");
  expect(chip.classList.contains("xref")).toBe(true);
  expect($("#ask-chat-log .turn-a").classList.contains("streaming")).toBe(false);
  // Nothing was written to the synthesis surface.
  expect($("#ask-result").textContent).toBe("");
});

it("rehydrates the stored corpus transcript when the view is re-entered", async () => {
  mockApi({
    conversations: [{ id: "conv-c1", paper_id: null, title: "Disagreements", updated_at: new Date().toISOString() }],
    messages: [
      { role: "user", text: "Where does the literature disagree?" },
      { role: "assistant", text: "On evaluation protocol.", sources: [] },
    ],
  });
  const ask = await openCorpusChat();

  await vi.waitFor(() => expect($("#ask-chat-log .turn-a").textContent).toContain("On evaluation protocol."));
  // A stored transcript is history, not an arrival: no entrance animation.
  expect($("#ask-chat-log .turn").classList.contains("settled")).toBe(true);
  expect($("#ask-chat-history").hidden).toBe(false);
  expect($("#ask-chat-clear").hidden).toBe(false);

  // Coming back re-attaches the same transcript without re-fetching it.
  ask.activate();
  expect($("#ask-chat-log .turn-a").textContent).toContain("On evaluation protocol.");
  expect(sent("/conversations?paper_id=").length).toBe(1);
});

it("says so when the server cannot hold a corpus conversation, and retries", async () => {
  mockApi({ noConversations: true });
  await openCorpusChat();
  await vi.waitFor(() => expect(sent("/conversations?paper_id=").length).toBe(1));

  askCorpus("Where does the literature disagree?");

  // There is no stateless corpus shape to fall back to, so the turn says that
  // rather than posting a body the server would reject.
  await vi.waitFor(() => expect($("#ask-chat-log .turn-err")).not.toBeNull());
  expect($("#ask-chat-log .turn-err").textContent).toContain("does not support corpus-wide conversations");
  expect(sent("/chat/stream").length).toBe(0);
  expect($<HTMLButtonElement>("#ask-chat-send").disabled).toBe(false);
});

it("switches the view between chat, report and search", async () => {
  mockApi({});
  await openCorpusChat();
  const buttons = Array.from(document.querySelectorAll<HTMLButtonElement>("#ask-mode-seg button"));
  const [chat, report, search] = buttons;

  // Chat is where the view opens: its surface is up, the synthesis form is not.
  expect(chat.getAttribute("aria-pressed")).toBe("true");
  expect($("#ask-chat").hidden).toBe(false);
  expect($("#ask-form").hidden).toBe(true);
  expect($("#ask-result").hidden).toBe(true);
  // Growing the corpus stays reachable from every mode.
  expect($("#grow-fold").hidden).toBe(false);

  report.click();
  expect($("#ask-chat").hidden).toBe(true);
  expect($("#ask-form").hidden).toBe(false);
  expect($("#ask-result").hidden).toBe(false);
  expect($("#ask-btn").classList.contains("primary")).toBe(true);
  expect($("#search-btn").classList.contains("ghost")).toBe(true);
  expect($("#ask-lede").textContent).toContain("grounded synthesis");

  // Both answers stay reachable; Search only moves the emphasis.
  search.click();
  expect($("#ask-btn").classList.contains("ghost")).toBe(true);
  expect($("#search-btn").classList.contains("primary")).toBe(true);
  // Enter in the shared question box means Search now, not synthesis.
  $<HTMLInputElement>("#ask-query").value = "graph retrieval";
  $<HTMLFormElement>("#ask-form").dispatchEvent(new Event("submit", { cancelable: true }));
  await vi.waitFor(() => expect(sent("/search").length).toBe(1));
  expect(sent("/synthesize/jobs").length).toBe(0);

  // The chosen mode survives a reload of the view.
  vi.resetModules();
  const reopened = await import("../frontend/ask.js");
  reopened.init();
  expect($("#ask-mode-seg button[data-ask-mode='search']").getAttribute("aria-pressed")).toBe("true");
});
