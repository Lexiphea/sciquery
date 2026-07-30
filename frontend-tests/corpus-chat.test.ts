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
  // Answers /conversations POST with a 404, leaving GET working: an older
  // backend that lists conversations but cannot open one.
  noNewConversations?: boolean;
  // Typeahead hits for the comparison picker.
  papers?: Array<Record<string, unknown>>;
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
      if (path.startsWith("/papers?")) return Promise.resolve(Response.json(fixture.papers || []));
      if (path === "/conversations" && init?.method === "POST") {
        if (fixture.noNewConversations) return Promise.resolve(Response.json({ detail: "Not found" }, { status: 404 }));
        const body = bodies[bodies.length - 1].body as { paper_ids?: string[] } | undefined;
        return Promise.resolve(Response.json(body?.paper_ids ? { id: "conv-cmp" } : { id: "conv-c1" }));
      }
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

// ---------------------------------------------------------------------
// Comparison scope: the same panel, pinned to 2–3 chosen papers.
// ---------------------------------------------------------------------
const COMPARE_PAPERS = [
  { paper_id: "p1", title: "Neural Retrieval", authors: ["Ada"], year: 2024 },
  { paper_id: "p2", title: "Citation Graphs", authors: ["Grace"], year: 2022 },
  { paper_id: "p3", title: "Survey of Retrieval", authors: ["Alan"], year: 2025 },
];

// Type into the picker and take the suggestion for `title`.
async function pickPaper(title: string): Promise<void> {
  const input = $<HTMLInputElement>("#ask-compare-input");
  input.value = title;
  input.dispatchEvent(new Event("input"));
  await vi.waitFor(() => {
    const hit = Array.from(document.querySelectorAll<HTMLButtonElement>("#ask-compare-suggest button")).find((button) =>
      button.textContent?.includes(title),
    );
    if (!hit) throw new Error(`No suggestion for ${title}`);
    hit.click();
  });
}

function chipLabels(): string[] {
  return Array.from(document.querySelectorAll("#ask-compare-chips .fc-text")).map((chip) => chip.textContent ?? "");
}

async function beginComparison(titles: string[]): Promise<void> {
  $("#ask-compare-toggle").click();
  for (const title of titles) await pickPaper(title);
  $("#ask-compare-start").click();
}

it("opens a comparison conversation over the picked papers and names them", async () => {
  mockApi({
    papers: COMPARE_PAPERS,
    stream: (send, close) => {
      send('event: answer\ndata: {"text":"They differ in retrieval [S1].","citations":[],"sources":[]}\n\n');
      send("event: done\ndata: {}\n\n");
      close();
    },
  });
  await openCorpusChat();
  await vi.waitFor(() => expect(sent("/conversations?paper_id=").length).toBe(1));

  $("#ask-compare-toggle").click();
  expect($("#ask-compare-bar").hidden).toBe(false);
  // Two papers is the floor, so one chip is not yet a comparison.
  await pickPaper("Neural Retrieval");
  expect($<HTMLButtonElement>("#ask-compare-start").disabled).toBe(true);
  expect($("#ask-compare-note").textContent).toContain("Pick 2–3 papers");
  await pickPaper("Citation Graphs");
  expect(chipLabels()).toEqual(["Neural Retrieval", "Citation Graphs"]);
  expect($<HTMLButtonElement>("#ask-compare-start").disabled).toBe(false);

  $("#ask-compare-start").click();

  // The scope is declared on the wire as paper_ids — never alongside a paper_id,
  // which the server would reject.
  await vi.waitFor(() => expect(sent("/conversations").length).toBe(1));
  expect(sent("/conversations")[0]).toEqual({ paper_ids: ["p1", "p2"] });
  // Both the header and the empty transcript name what is being compared.
  expect($("#ask-chat-scope").textContent).toBe("Comparing: Neural Retrieval vs Citation Graphs");
  expect($("#ask-chat-log .chat-empty").textContent).toContain("Comparing Neural Retrieval vs Citation Graphs");

  askCorpus("How do their methods differ?");
  await vi.waitFor(() => expect($("#ask-chat-log .turn-a").textContent).toContain("They differ in retrieval"));
  expect(sent("/chat/stream")[0]).toEqual({
    conversation_id: "conv-cmp",
    message: "How do their methods differ?",
  });
});

it("stops the comparison picker at three papers and ignores a repeat", async () => {
  mockApi({ papers: COMPARE_PAPERS });
  await openCorpusChat();

  $("#ask-compare-toggle").click();
  await pickPaper("Neural Retrieval");
  await pickPaper("Neural Retrieval"); // the same paper cannot compare with itself
  expect(chipLabels()).toEqual(["Neural Retrieval"]);
  await pickPaper("Citation Graphs");
  await pickPaper("Survey of Retrieval");
  expect(chipLabels()).toHaveLength(3);
  // At the limit the input goes away rather than accepting a fourth pick.
  expect($("#ask-compare-pick").hidden).toBe(true);
  expect($("#ask-compare-note").textContent).toContain("Three papers is the limit");
});

it("labels comparison conversations in the history menu", async () => {
  mockApi({
    conversations: [
      {
        id: "conv-cmp-old",
        paper_id: null,
        paper_ids: ["p1", "p2"],
        title: "Comparing: Neural Retrieval vs Citation Graphs",
        updated_at: new Date().toISOString(),
      },
      {
        id: "conv-c1",
        paper_id: null,
        paper_ids: null,
        title: "Where does it split?",
        updated_at: new Date().toISOString(),
      },
    ],
    messages: [],
    papers: COMPARE_PAPERS,
  });
  await openCorpusChat();
  await vi.waitFor(() => expect($("#ask-chat-history").hidden).toBe(false));

  $("#ask-chat-history").click();
  const rows = Array.from(document.querySelectorAll("#ask-chat-history-menu .sg-title")).map((r) => r.textContent);
  // A comparison keeps the papers as its name, so history says what it compares.
  expect(rows).toEqual(["Comparing: Neural Retrieval vs Citation Graphs", "Where does it split?"]);
});

it("returns to the corpus conversation when the comparison is left, keeping its transcript", async () => {
  mockApi({
    conversations: [
      { id: "conv-c1", paper_id: null, paper_ids: null, title: "Corpus", updated_at: new Date().toISOString() },
    ],
    messages: [
      { role: "user", text: "Where does the literature disagree?" },
      { role: "assistant", text: "On evaluation protocol.", sources: [] },
    ],
    papers: COMPARE_PAPERS,
  });
  await openCorpusChat();
  await vi.waitFor(() => expect($("#ask-chat-log .turn-a").textContent).toContain("On evaluation protocol."));

  await beginComparison(["Neural Retrieval", "Citation Graphs"]);
  await vi.waitFor(() => expect(sent("/conversations").length).toBe(1));
  // The comparison starts empty; the corpus transcript is not carried into it.
  expect(document.querySelector("#ask-chat-log .turn")).toBeNull();

  // "New" in a comparison has nowhere to go but back to the corpus.
  $("#ask-chat-clear").click();
  await vi.waitFor(() => expect(document.querySelector("#ask-chat-log .turn-a")).not.toBeNull());
  expect($("#ask-chat-log .turn-a").textContent).toContain("On evaluation protocol.");
  expect($("#ask-chat-scope").textContent).toBe("Across the corpus");
  expect($("#ask-compare-bar").hidden).toBe(true);
  // Leaving is not starting: no second conversation was created.
  expect(sent("/conversations").length).toBe(1);
});

// Every comparison lives under the same panel key, so a turn from the one that
// was left must not settle onto the one that replaced it.
it("keeps a left comparison's settling turn off the next comparison", async () => {
  // One entry per /chat/stream call, each held open until the test ends it.
  const streams: Array<{ close: () => void }> = [];
  mockApi({
    papers: COMPARE_PAPERS,
    stream: (send, close) => {
      streams.push({ close });
      send('event: answer_delta\ndata: {"text":"Half an answer"}\n\n');
    },
  });
  await openCorpusChat();
  await vi.waitFor(() => expect(sent("/conversations?paper_id=").length).toBe(1));
  const send = $<HTMLButtonElement>("#ask-chat-send");

  // The comparison's conversation is let resolve before the question: a question
  // asked inside the creation is its own story, told in chat.test.ts.
  const started = async (titles: string[], nth: number): Promise<void> => {
    await beginComparison(titles);
    await vi.waitFor(() => expect(sent("/conversations").length).toBe(nth));
    await new Promise((resolve) => setTimeout(resolve, 0));
  };

  await started(["Neural Retrieval", "Citation Graphs"], 1);
  askCorpus("How do their methods differ?");
  await vi.waitFor(() => expect(send.textContent).toBe("Stop"));
  await vi.waitFor(() => expect($("#ask-chat-log .turn-a").textContent).toContain("Half an answer"));

  // Left mid-stream, and a different pair compared instead.
  $("#ask-compare-cancel").click();
  expect(send.textContent).toBe("Ask");
  await started(["Neural Retrieval", "Survey of Retrieval"], 2);
  expect(sent("/conversations")[1]).toEqual({ paper_ids: ["p1", "p3"] });
  askCorpus("Where do they agree?");
  await vi.waitFor(() => expect(streams.length).toBe(2));
  await vi.waitFor(() => expect(send.textContent).toBe("Stop"));

  // Only now does the abandoned stream end. Its turn has nowhere to settle: the
  // Stop control still belongs to the comparison on screen, whose transcript
  // holds its own question and nothing else.
  streams[0].close();
  await new Promise((resolve) => setTimeout(resolve, 0));

  expect(send.textContent).toBe("Stop");
  expect(document.querySelectorAll("#ask-chat-log .turn")).toHaveLength(1);
  expect($("#ask-chat-log .turn-q").textContent).toBe("Where do they agree?");
  expect(document.querySelector("#ask-chat-log .turn-err")).toBeNull();
});

it("drops a chip back into the picker, and says so when the server cannot hold a comparison", async () => {
  mockApi({ papers: COMPARE_PAPERS, noNewConversations: true });
  await openCorpusChat();

  await beginComparison(["Neural Retrieval", "Citation Graphs"]);

  // The comparison could not be stored, so the corpus is handed back with a
  // quiet notice rather than an empty scope that cannot answer.
  await vi.waitFor(() => expect($("#ask-compare-note").textContent).toContain("cannot hold a comparison"));
  expect($("#ask-chat-scope").textContent).toBe("Across the corpus");
  // The chips survive so the picker can be retried or trimmed.
  expect(chipLabels()).toEqual(["Neural Retrieval", "Citation Graphs"]);
  $<HTMLButtonElement>("#ask-compare-chips .fc-x").click();
  expect(chipLabels()).toEqual(["Citation Graphs"]);
  // Dropping the last chip closes the picker altogether.
  $<HTMLButtonElement>("#ask-compare-chips .fc-x").click();
  expect($("#ask-compare-bar").hidden).toBe(true);
  expect($("#ask-compare-toggle").hidden).toBe(false);
});
