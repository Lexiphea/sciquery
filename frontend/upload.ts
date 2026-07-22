// Drag-drop / file-pick PDF upload, with a per-stage ingestion progress bar
// driven by the /ingest/upload/stream SSE events.
import { sseStream } from "./api.js";
import { el, statusLine } from "./dom.js";
import type { UploadResult } from "./types.js";

interface Stage {
  label: string;
  from: number;
  to: number;
  ms: number;
}

// `from`/`to` bound each stage's share of the bar; the fill jumps to `from` on
// arrival and then creeps toward `to` over `ms` so a slow stage still reads as live.
const STAGES: Record<string, Stage> = {
  parsing: { label: "Parsing PDF…", from: 15, to: 60, ms: 12000 },
  metadata: { label: "Extracting metadata…", from: 60, to: 68, ms: 2500 },
  enriching: { label: "Fetching metadata…", from: 68, to: 76, ms: 5000 },
  storing: { label: "Storing chunks…", from: 76, to: 83, ms: 3000 },
  indexing: { label: "Building search index…", from: 83, to: 95, ms: 9000 },
};

function uploadResult(value: unknown): UploadResult | null {
  if (!value || typeof value !== "object") return null;
  if (!("paper_id" in value) || typeof value.paper_id !== "string") return null;
  if (!("chunks" in value) || typeof value.chunks !== "number") return null;
  return { paper_id: value.paper_id, chunks: value.chunks };
}

function responseDetail(value: unknown): string | null {
  return value && typeof value === "object" && "detail" in value && typeof value.detail === "string"
    ? value.detail
    : null;
}

function stageOf(payload: unknown): Stage | null {
  if (!payload || typeof payload !== "object" || !("stage" in payload)) return null;
  return typeof payload.stage === "string" ? STAGES[payload.stage] || null : null;
}

// The bar is a sibling of the status line because statusLine() rewrites the
// status node wholesale on every stage label.
function showProgress(status: HTMLElement): HTMLElement {
  const bar = el(
    '<div class="progress" role="progressbar" aria-valuemin="0" aria-valuemax="100"><span class="progress-fill"></span></div>',
  );
  status.insertAdjacentElement("afterend", bar);
  advance(bar, 5, 5, 0);
  return bar;
}

function advance(bar: HTMLElement, from: number, to: number, ms: number): void {
  const fill = bar.firstElementChild;
  if (!(fill instanceof HTMLElement)) return;
  fill.style.transition = "none";
  fill.style.width = from + "%";
  fill.getBoundingClientRect(); // commit the jump before starting the creep
  fill.style.transition = "width " + ms + "ms linear";
  fill.style.width = to + "%";
  bar.setAttribute("aria-valuenow", String(from));
}

export function wireDropzone(
  zone: HTMLElement,
  input: HTMLInputElement,
  status: HTMLElement,
  onDone?: (result: UploadResult) => void,
): void {
  let dragDepth = 0;

  async function upload(file?: File): Promise<void> {
    if (!file) return;
    const isPdf = file.type === "application/pdf" || /\.pdf$/i.test(file.name);
    if (!isPdf) {
      statusLine(status, "Choose a PDF file.", "error");
      return;
    }
    if (file.size > 50 * 1024 * 1024) {
      statusLine(status, "That PDF is larger than 50 MB.", "error");
      return;
    }
    zone.classList.add("uploading");
    zone.setAttribute("aria-busy", "true");
    input.disabled = true;
    statusLine(status, "Uploading " + file.name + "…");
    const bar = showProgress(status);
    const body = new FormData();
    body.append("file", file, file.name);
    // Held on an object so the post-stream reads are not narrowed away by the
    // assignments happening inside the event callback.
    const received: { result: UploadResult | null; error: string | null; done: boolean } = {
      result: null,
      error: null,
      done: false,
    };
    // The result/error event is authoritative; abort the stream once it arrives
    // so a proxy holding the connection open can't leave the UI stuck busy.
    const control = new AbortController();
    try {
      try {
        await sseStream(
          "/ingest/upload/stream",
          body,
          (event: string, payload: unknown) => {
            if (event === "stage") {
              const stage = stageOf(payload);
              if (stage) {
                statusLine(status, stage.label);
                advance(bar, stage.from, stage.to, stage.ms);
              }
            } else if (event === "result") {
              received.result = uploadResult(payload);
              received.done = true;
              control.abort();
            } else if (event === "error") {
              received.error = responseDetail(payload) || "Ingestion failed.";
              received.done = true;
              control.abort();
            }
          },
          control.signal,
        );
      } catch (error: unknown) {
        // Transport failures after the terminal event (our own abort included)
        // don't change the outcome; before it, they are the outcome.
        if (!received.done) throw error;
      }
      if (received.error) throw new Error(received.error);
      const data = received.result;
      if (!data) throw new Error("The server returned an invalid upload response.");
      advance(bar, 100, 100, 0);
      statusLine(status, "Added " + file.name + " · " + data.chunks + " searchable chunks", "success");
      onDone?.(data);
    } catch (error: unknown) {
      const message = error instanceof Error ? error.message : String(error);
      statusLine(status, "Upload failed: " + message, "error");
    } finally {
      // Let the final frame paint before the bar goes away.
      setTimeout(() => bar.remove(), 180);
      zone.classList.remove("uploading", "dragging");
      zone.removeAttribute("aria-busy");
      input.disabled = false;
      input.value = "";
    }
  }

  input.addEventListener("change", () => upload(input.files?.[0]));
  zone.addEventListener("keydown", (event: KeyboardEvent) => {
    if ((event.key === "Enter" || event.key === " ") && !input.disabled) {
      event.preventDefault();
      input.click();
    }
  });
  zone.addEventListener("dragenter", (event: DragEvent) => {
    event.preventDefault();
    dragDepth += 1;
    if (!zone.classList.contains("uploading")) zone.classList.add("dragging");
  });
  zone.addEventListener("dragover", (event: DragEvent) => event.preventDefault());
  zone.addEventListener("dragleave", (event: DragEvent) => {
    event.preventDefault();
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) zone.classList.remove("dragging");
  });
  zone.addEventListener("drop", (event: DragEvent) => {
    event.preventDefault();
    dragDepth = 0;
    zone.classList.remove("dragging");
    if (!zone.classList.contains("uploading")) upload(event.dataTransfer?.files[0]);
  });
}
