import { readFileSync } from "node:fs";
import { beforeEach, expect, it, vi } from "vitest";

const shell = readFileSync("src/sciquery/api/static/index.html", "utf8");

vi.mock("pdfjs-dist", () => {
  class GlobalWorkerOptions {
    static workerSrc = "";
  }
  return {
    GlobalWorkerOptions,
    getDocument: () => ({ promise: Promise.reject(new Error("no pdf in chat tests")) }),
    TextLayer: class {
      async render() {}
    },
  };
});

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

interface StoredMessage {
  role: string;
  text: string;
}
interface ChatFixture {
  conversations?: Array<Record<string, unknown>>;
  messages?: StoredMessage[];
  // Extra library rows, for the tests that switch papers mid-stream.
  papers?: Array<Record<string, unknown>>;
  // Hold POST /conversations open, so a gesture can land while a scope's first
  // question is still waiting on the conversation it will be posted to.
  holdNewConversation?: boolean;
  // Feed the /chat/stream response body; `close` ends the stream.
  stream?: (send: (block: string) => void, close: () => void, signal: AbortSignal | null) => void;
}

const encoder = new TextEncoder();
let releaseConversation: (() => void) | null = null;

function streamCalls(): number {
  return vi.mocked(fetch).mock.calls.filter(([input]) => String(input) === "/chat/stream").length;
}

function lastStreamBody(): Record<string, unknown> {
  const calls = vi.mocked(fetch).mock.calls.filter(([input]) => String(input) === "/chat/stream");
  return JSON.parse(String(calls.at(-1)?.[1]?.body || "{}"));
}

function mockApi(fixture: ChatFixture): void {
  vi.stubGlobal(
    "fetch",
    vi.fn((input, init?: RequestInit) => {
      const path = String(input);
      if (path.startsWith("/papers?")) {
        return Promise.resolve(
          Response.json(fixture.papers || [{ paper_id: "paper-1", title: "Typed PDF", authors: [], year: 2025 }]),
        );
      }
      if (path === "/conversations" && init?.method === "POST") {
        const created = Response.json({ id: "conv-1" });
        if (!fixture.holdNewConversation) return Promise.resolve(created);
        return new Promise((resolve) => {
          releaseConversation = () => resolve(created);
        });
      }
      if (path.startsWith("/conversations?")) return Promise.resolve(Response.json(fixture.conversations || []));
      if (path.endsWith("/messages")) return Promise.resolve(Response.json(fixture.messages || []));
      if (path === "/chat/stream") {
        const signal = init?.signal || null;
        const body = new ReadableStream({
          start(controller) {
            const send = (block: string) => controller.enqueue(encoder.encode(block));
            signal?.addEventListener("abort", () => controller.error(new DOMException("aborted", "AbortError")));
            fixture.stream?.(send, () => controller.close(), signal);
          },
        });
        return Promise.resolve(new Response(body));
      }
      if (path.endsWith("/pdf")) return Promise.resolve(new Response(null, { status: 200 }));
      return Promise.resolve(Response.json({}));
    }),
  );
}

beforeEach(() => {
  vi.resetModules();
  releaseConversation = null;
  document.documentElement.innerHTML = shell;
  vi.stubGlobal("localStorage", memoryStorage());
  window.matchMedia = vi.fn().mockReturnValue({
    matches: false,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  });
  window.requestAnimationFrame = (callback) => window.setTimeout(() => callback(0), 0);
  vi.stubGlobal(
    "IntersectionObserver",
    class {
      observe() {}
      disconnect() {}
    },
  );
});

async function openChat() {
  const read = await import("../frontend/read.js");
  read.init();
  await read.activate();
  await vi.waitFor(() => expect(document.querySelector("#reader-title")?.textContent).toBe("Typed PDF"));
  // The panel ships in its own chunk; its transcript container landing in the
  // log is the signal that the dynamic import resolved and the form is wired.
  await vi.waitFor(() => expect(document.querySelector("#chat-log .chat-turns")).not.toBeNull());
  return read;
}

function ask(question: string): void {
  const input = document.querySelector<HTMLTextAreaElement>("#chat-input");
  if (!input) throw new Error("Chat fixture is incomplete");
  input.value = question;
  document.querySelector<HTMLFormElement>("#chat-form")?.dispatchEvent(new Event("submit", { cancelable: true }));
}

it("sends the PDF page in view with a paper-scoped turn", async () => {
  mockApi({
    stream: (_send, close) => close(),
  });
  await openChat();

  ask("What is this section saying?");

  await vi.waitFor(() => expect(streamCalls()).toBe(1));
  expect(lastStreamBody()).toEqual({
    conversation_id: "conv-1",
    message: "What is this section saying?",
    current_page: 1,
  });
});

it("settles a stream that ends with no answer text into a retryable error", async () => {
  mockApi({
    stream: (send, close) => {
      send('event: status\ndata: {"stage":"thinking"}\n\n');
      send('event: answer\ndata: {"text":"","sources":[],"citations":[]}\n\n');
      send("event: done\ndata: {}\n\n");
      close();
    },
  });
  await openChat();

  ask("What is the contribution?");

  await vi.waitFor(() => expect(document.querySelector(".turn-err")).not.toBeNull());
  const err = document.querySelector<HTMLElement>(".turn-err");
  expect(err?.textContent).toContain("The model returned no answer.");
  expect(err?.querySelector(".retry")).not.toBeNull();
  // No empty answer bubble, and the ticker is gone rather than left spinning.
  expect(document.querySelector(".turn-a")).toBeNull();
  expect(document.querySelector(".worklog-line")).toBeNull();
  expect(document.querySelector<HTMLButtonElement>("#chat-send")?.disabled).toBe(false);
});

it("keeps streamed prose when the final answer payload comes back empty", async () => {
  mockApi({
    stream: (send, close) => {
      send('event: answer_delta\ndata: {"text":"Partial prose."}\n\n');
      send('event: answer\ndata: {"text":"","sources":[],"citations":[]}\n\n');
      close();
    },
  });
  await openChat();

  ask("What is the contribution?");

  await vi.waitFor(() => expect(document.querySelector(".turn-a")?.textContent).toContain("Partial prose."));
  expect(document.querySelector(".turn-err")).toBeNull();
  expect(document.querySelector(".turn-a.streaming")).toBeNull();
});

it("flags a hydrated question whose stored answer is empty", async () => {
  mockApi({
    conversations: [{ id: "conv-1", paper_id: "paper-1", title: "Old", updated_at: new Date().toISOString() }],
    messages: [
      { role: "user", text: "Answered question?" },
      { role: "assistant", text: "A real answer." },
      { role: "user", text: "Orphaned question?" },
      { role: "assistant", text: "" },
    ],
  });
  await openChat();

  await vi.waitFor(() => expect(document.querySelectorAll(".turn")).toHaveLength(2));
  const turns = document.querySelectorAll<HTMLElement>(".turn");
  expect(turns[0].querySelector(".turn-a")?.textContent).toContain("A real answer.");
  expect(turns[0].querySelector(".turn-err")).toBeNull();
  expect(turns[1].querySelector(".turn-err")?.textContent).toContain("No answer was recorded");
  expect(turns[1].querySelector(".turn-err .retry")).not.toBeNull();
});

it("flags a hydrated question with no assistant message at all", async () => {
  mockApi({
    conversations: [{ id: "conv-1", paper_id: "paper-1", title: "Old", updated_at: new Date().toISOString() }],
    messages: [{ role: "user", text: "Dangling question?" }],
  });
  await openChat();

  await vi.waitFor(() => expect(document.querySelector(".turn-err")).not.toBeNull());
  expect(document.querySelector(".turn-err")?.textContent).toContain("No answer was recorded");
});

it("turns the ask button into a stop control that settles the partial answer", async () => {
  mockApi({
    stream: (send) => {
      send('event: answer_delta\ndata: {"text":"Half an answer"}\n\n');
    },
  });
  await openChat();
  const send = document.querySelector<HTMLButtonElement>("#chat-send");
  if (!send) throw new Error("Chat fixture is incomplete");

  ask("What is the contribution?");

  await vi.waitFor(() => expect(send.textContent).toBe("Stop"));
  expect(send.disabled).toBe(false);
  expect(send.classList.contains("stop")).toBe(true);
  await vi.waitFor(() => expect(document.querySelector(".turn-a")?.textContent).toContain("Half an answer"));

  send.click();

  await vi.waitFor(() => expect(send.textContent).toBe("Ask"));
  expect(send.classList.contains("stop")).toBe(false);
  expect(send.classList.contains("primary")).toBe(true);
  // The partial text stays, settled, with no error box over it.
  expect(document.querySelector(".turn-a")?.textContent).toContain("Half an answer");
  expect(document.querySelector(".turn-a.streaming")).toBeNull();
  expect(document.querySelector(".turn-err")).toBeNull();
});

// Switching papers mid-stream used to raise a window.confirm. It now just
// stops the stream: the partial answer settles into the transcript it belongs
// to, so there is nothing to confirm away.
it("stops a live stream and switches papers without asking first", async () => {
  mockApi({
    papers: [
      { paper_id: "paper-1", title: "Typed PDF", authors: [], year: 2025 },
      { paper_id: "paper-2", title: "Another Paper", authors: [], year: 2024 },
    ],
    stream: (send) => {
      send('event: answer_delta\ndata: {"text":"Half an answer"}\n\n');
    },
  });
  const confirmSpy = vi.fn(() => true);
  vi.stubGlobal("confirm", confirmSpy);
  await openChat();
  const send = document.querySelector<HTMLButtonElement>("#chat-send");
  const rows = document.querySelectorAll<HTMLButtonElement>(".lib-item");
  if (!send || rows.length !== 2) throw new Error("Chat fixture is incomplete");

  ask("What is the contribution?");
  await vi.waitFor(() => expect(send.textContent).toBe("Stop"));
  await vi.waitFor(() => expect(document.querySelector(".turn-a")?.textContent).toContain("Half an answer"));

  rows[1].click();

  await vi.waitFor(() => expect(document.querySelector("#reader-title")?.textContent).toBe("Another Paper"));
  expect(confirmSpy).not.toHaveBeenCalled();
  // The switch is quiet but not silent, and the new paper's chat is idle.
  await vi.waitFor(() =>
    expect(document.querySelector("#toast")?.textContent).toContain("Stopped the previous answer"),
  );
  expect(send.textContent).toBe("Ask");

  // Back on paper-1: the partial text is still there, settled.
  rows[0].click();
  await vi.waitFor(() => expect(document.querySelector("#reader-title")?.textContent).toBe("Typed PDF"));
  expect(document.querySelector(".turn-a")?.textContent).toContain("Half an answer");
  expect(document.querySelector(".turn-a.streaming")).toBeNull();
  expect(document.querySelector(".turn-err")).toBeNull();
});

// Escape is the stop gesture; Enter mid-stream does nothing.
it("ignores Enter in the composer while this paper's answer is streaming", async () => {
  mockApi({
    stream: (send) => {
      send('event: answer_delta\ndata: {"text":"Half an answer"}\n\n');
    },
  });
  await openChat();
  const input = document.querySelector<HTMLTextAreaElement>("#chat-input");
  const send = document.querySelector<HTMLButtonElement>("#chat-send");
  if (!input || !send) throw new Error("Chat fixture is incomplete");

  ask("What is the contribution?");
  await vi.waitFor(() => expect(send.textContent).toBe("Stop"));

  input.value = "and the limitations?";
  input.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
  await new Promise((resolve) => setTimeout(resolve, 0));

  expect(document.querySelectorAll(".turn")).toHaveLength(1);
  expect(input.value).toBe("and the limitations?");
  expect(document.querySelector<HTMLElement>("#toast")?.hidden).toBe(true);
});

// A stream outliving its paper would go on talking to a conversation the server
// has just deleted.
it("stops a live stream when its paper is deleted", async () => {
  let aborted = false;
  mockApi({
    papers: [
      { paper_id: "paper-1", title: "Typed PDF", authors: [], year: 2025 },
      { paper_id: "paper-2", title: "Another Paper", authors: [], year: 2024 },
    ],
    stream: (send, _close, signal) => {
      send('event: answer_delta\ndata: {"text":"Half an answer"}\n\n');
      signal?.addEventListener("abort", () => {
        aborted = true;
      });
    },
  });
  await openChat();
  const send = document.querySelector<HTMLButtonElement>("#chat-send");
  if (!send) throw new Error("Chat fixture is incomplete");

  ask("What is the contribution?");
  await vi.waitFor(() => expect(send.textContent).toBe("Stop"));
  await vi.waitFor(() => expect(document.querySelector(".turn-a")?.textContent).toContain("Half an answer"));

  const deleteFrom = (row: HTMLElement): void => {
    row.querySelector<HTMLButtonElement>(".lib-item-menu-button")?.click();
    row.querySelector<HTMLButtonElement>(".paper-delete")?.click();
  };
  deleteFrom(document.querySelectorAll<HTMLElement>(".lib-item-wrap")[0]);
  // A second delete commits the first out of its undo window without a six-second
  // wait — the same path the timer takes.
  deleteFrom(document.querySelectorAll<HTMLElement>(".lib-item-wrap")[0]);

  await vi.waitFor(() => expect(aborted).toBe(true));
  // The send control speaks for whatever is on screen, and nothing is.
  await vi.waitFor(() => expect(send.textContent).toBe("Ask"));
});

// Opening a conversation is a round trip, and the reader can leave inside it.
// The question stays where it was asked, retryable, rather than dangling with no
// answer and no way to ask for one.
it("leaves a question asked while the conversation was opening retryable", async () => {
  mockApi({
    papers: [
      { paper_id: "paper-1", title: "Typed PDF", authors: [], year: 2025 },
      { paper_id: "paper-2", title: "Another Paper", authors: [], year: 2024 },
    ],
    holdNewConversation: true,
    stream: (send, close) => {
      send('event: answer\ndata: {"text":"An answer at last.","citations":[],"sources":[]}\n\n');
      close();
    },
  });
  await openChat();
  const rows = document.querySelectorAll<HTMLButtonElement>(".lib-item");
  const send = document.querySelector<HTMLButtonElement>("#chat-send");
  if (!send || rows.length !== 2) throw new Error("Chat fixture is incomplete");

  ask("What is the contribution?");
  await vi.waitFor(() => expect(releaseConversation).not.toBeNull());

  // Away to another paper before paper-1 has a conversation to post into, and
  // only then does the creation resolve.
  rows[1].click();
  await vi.waitFor(() => expect(document.querySelector("#reader-title")?.textContent).toBe("Another Paper"));
  releaseConversation?.();
  await new Promise((resolve) => setTimeout(resolve, 0));

  // Nothing was streamed, and nothing landed in the paper now on screen.
  expect(streamCalls()).toBe(0);
  expect(document.querySelector("#chat-log .turn")).toBeNull();
  expect(send.textContent).toBe("Ask");

  rows[0].click();
  await vi.waitFor(() => expect(document.querySelector("#reader-title")?.textContent).toBe("Typed PDF"));
  await vi.waitFor(() => expect(document.querySelector(".turn-err")).not.toBeNull());
  const err = document.querySelector<HTMLElement>(".turn-err");
  expect(err?.textContent).toContain("never sent");
  expect(document.querySelector(".turn-q")?.textContent).toBe("What is the contribution?");
  expect(send.disabled).toBe(false);

  err?.querySelector<HTMLButtonElement>(".retry")?.click();

  await vi.waitFor(() => expect(document.querySelector(".turn-a")?.textContent).toContain("An answer at last."));
  expect(document.querySelector(".turn-err")).toBeNull();
  expect(streamCalls()).toBe(1);
});

it("reports a stop that lands before any text arrives", async () => {
  mockApi({ stream: () => {} });
  await openChat();
  const send = document.querySelector<HTMLButtonElement>("#chat-send");
  if (!send) throw new Error("Chat fixture is incomplete");

  ask("What is the contribution?");
  await vi.waitFor(() => expect(send.textContent).toBe("Stop"));

  send.click();

  await vi.waitFor(() => expect(document.querySelector(".turn-err")?.textContent).toContain("Stopped."));
  expect(send.textContent).toBe("Ask");
});
