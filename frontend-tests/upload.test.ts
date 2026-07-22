import { beforeEach, describe, expect, it, vi } from "vitest";
import type { UploadResult } from "../frontend/types.js";
import { wireDropzone } from "../frontend/upload.js";

function setup(onDone: (result: UploadResult) => void = vi.fn()) {
  document.body.innerHTML = '<div id="zone"></div><input id="file" type="file"><p id="status"></p>';
  const zone = document.querySelector<HTMLElement>("#zone");
  const input = document.querySelector<HTMLInputElement>("#file");
  const status = document.querySelector<HTMLElement>("#status");
  if (!zone || !input || !status) throw new Error("Upload fixture is incomplete");
  wireDropzone(zone, input, status, onDone);
  return { zone, input, status, onDone };
}

function choose(input: HTMLInputElement, file: File): void {
  Object.defineProperty(input, "files", { configurable: true, value: [file] });
  input.dispatchEvent(new Event("change"));
}

// Emits the given SSE blocks one chunk at a time so the reader sees them in order.
function sseResponse(blocks: string[]): Response {
  const encoder = new TextEncoder();
  return new Response(
    new ReadableStream({
      start(controller) {
        for (const block of blocks) controller.enqueue(encoder.encode(block));
        controller.close();
      },
    }),
  );
}

const STAGE_EVENTS = ["parsing", "metadata", "enriching", "storing", "indexing"].map(
  (stage) => `event: stage\ndata: {"stage":"${stage}"}\n\n`,
);

describe("PDF upload", () => {
  beforeEach(() => vi.restoreAllMocks());

  it("rejects a non-PDF before contacting the server", async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
    const { input, status } = setup();
    choose(input, new File(["notes"], "notes.txt", { type: "text/plain" }));
    await vi.waitFor(() => expect(status.textContent).toBe("Choose a PDF file."));
    expect(status.className).toContain("error");
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("reports a successful upload and passes the validated result", async () => {
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValue(
          sseResponse([
            ...STAGE_EVENTS,
            'event: result\ndata: {"paper_id":"paper-1","chunks":7,"citations":0,"indexed":true}\n\n',
          ]),
        ),
    );
    const onDone = vi.fn<(result: UploadResult) => void>();
    const { zone, input, status } = setup(onDone);
    choose(input, new File(["%PDF"], "study.pdf", { type: "application/pdf" }));
    await vi.waitFor(() => expect(onDone).toHaveBeenCalledWith({ paper_id: "paper-1", chunks: 7 }));
    expect(status.textContent).toBe("Added study.pdf · 7 searchable chunks");
    expect(status.className).toContain("success");
    expect(zone.hasAttribute("aria-busy")).toBe(false);
    expect(input.disabled).toBe(false);
  });

  it("shows each ingestion stage on the status line and the progress bar", async () => {
    let release: () => void = () => {};
    const held = new Promise<void>((resolve) => {
      release = resolve;
    });
    const encoder = new TextEncoder();
    const body = new ReadableStream({
      async start(controller) {
        for (const block of STAGE_EVENTS.slice(0, 3)) controller.enqueue(encoder.encode(block));
        await held;
        controller.enqueue(encoder.encode('event: result\ndata: {"paper_id":"paper-1","chunks":3}\n\n'));
        controller.close();
      },
    });
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(body)));
    const { input, status } = setup();
    choose(input, new File(["%PDF"], "study.pdf", { type: "application/pdf" }));

    expect(status.textContent).toBe("Uploading study.pdf…");
    await vi.waitFor(() => expect(status.textContent).toBe("Fetching metadata…"));
    const bar = document.querySelector(".progress");
    expect(bar?.getAttribute("role")).toBe("progressbar");
    expect(bar?.getAttribute("aria-valuenow")).toBe("68");
    expect(bar?.querySelector<HTMLElement>(".progress-fill")?.style.width).toBe("76%");

    release();
    await vi.waitFor(() => expect(status.textContent).toBe("Added study.pdf · 3 searchable chunks"));
  });

  it("surfaces a mid-pipeline error event and still re-enables the dropzone", async () => {
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValue(
          sseResponse([
            'event: stage\ndata: {"stage":"parsing"}\n\n',
            'event: error\ndata: {"detail":"Paper already exists"}\n\n',
          ]),
        ),
    );
    const onDone = vi.fn<(result: UploadResult) => void>();
    const { zone, input, status } = setup(onDone);
    choose(input, new File(["%PDF"], "study.pdf", { type: "application/pdf" }));

    await vi.waitFor(() => expect(status.textContent).toBe("Upload failed: Paper already exists"));
    expect(status.className).toContain("error");
    expect(onDone).not.toHaveBeenCalled();
    expect(zone.hasAttribute("aria-busy")).toBe(false);
    expect(input.disabled).toBe(false);
  });

  it("keeps the JSON detail path for pre-stream HTTP failures", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(Response.json({ detail: "Uploaded file must be a PDF" }, { status: 422 })),
    );
    const { zone, input, status } = setup();
    choose(input, new File(["%PDF"], "study.pdf", { type: "application/pdf" }));

    await vi.waitFor(() => expect(status.textContent).toBe("Upload failed: Uploaded file must be a PDF"));
    expect(status.className).toContain("error");
    expect(zone.hasAttribute("aria-busy")).toBe(false);
    expect(input.disabled).toBe(false);
  });
});
