import { describe, expect, it, vi } from "vitest";

import { ApiError, api, sseStream } from "../frontend/api.js";

describe("frontend API client", () => {
  it("surfaces structured API errors", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(
      Response.json({ detail: [{ msg: "query is required" }] }, { status: 422 }),
    ));

    await expect(api("/ask")).rejects.toEqual(
      expect.objectContaining({ message: "query is required", status: 422 }),
    );
  });

  it("turns network failures into ApiError without hiding aborts", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new Error("offline")));
    await expect(api("/papers")).rejects.toEqual(
      expect.objectContaining({ message: expect.stringContaining("offline") }),
    );
    await expect(api("/papers")).rejects.toBeInstanceOf(ApiError);
  });

  it("parses split SSE events and a final unterminated event", async () => {
    const encoder = new TextEncoder();
    const body = new ReadableStream({
      start(controller) {
        controller.enqueue(encoder.encode('event: status\ndata: {"message":"search'));
        controller.enqueue(encoder.encode('ing"}\n\nevent: done\ndata: {"answer":"yes"}'));
        controller.close();
      },
    });
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(body)));
    const events: Array<[string, unknown]> = [];

    await sseStream("/chat", { query: "why?" }, (event, payload) => {
      events.push([event, payload]);
    });

    expect(events).toEqual([
      ["status", { message: "searching" }],
      ["done", { answer: "yes" }],
    ]);
  });
});
