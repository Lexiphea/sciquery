// Drag-drop / file-pick PDF upload, with an ingestion stage checklist driven
// entirely by the /ingest/upload/stream SSE events. Nothing here moves on a
// timer: a stage only changes state when the server says so. The active stage
// carries an indeterminate shimmer, which reads as "working" without implying
// a percentage nobody can measure.
import { sseStream } from "./api.js";
import { el, esc, statusLine } from "./dom.js";
import type { UploadResult } from "./types.js";

// The server emits these in order; `enriching` is conditional (settings +
// whether the parsed metadata is enrichable), so a stage may be skipped.
const STAGES: ReadonlyArray<readonly [string, string]> = [
  ["parsing", "Parsing PDF"],
  ["metadata", "Reading metadata"],
  ["enriching", "Fetching metadata"],
  ["storing", "Storing chunks"],
  ["indexing", "Building search index"],
];

const MARKS: Record<string, string> = {
  pending: "·",
  active: "▸",
  done: "✓",
  skipped: "–",
  failed: "✕",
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

function stageName(payload: unknown): string | null {
  if (!payload || typeof payload !== "object" || !("stage" in payload)) return null;
  return typeof payload.stage === "string" ? payload.stage : null;
}

// A pending → active → done checklist. `aria-valuenow` counts stages the
// server has actually finished, so it never claims progress that did not happen.
class StageChecklist {
  private root: HTMLElement;
  private items = new Map<string, HTMLElement>();
  private activeIndex = -1;

  constructor(anchor: HTMLElement) {
    this.root = el(
      '<div class="stage-list" role="progressbar" aria-label="Ingestion progress" ' +
        'aria-valuemin="0" aria-valuemax="' +
        STAGES.length +
        '" aria-valuenow="0"></div>',
    );
    for (const [key, label] of STAGES) {
      const item = el(
        '<div class="stage" data-stage="' +
          key +
          '" data-state="pending"><span class="stage-mark" aria-hidden="true">' +
          MARKS.pending +
          '</span><span class="stage-name">' +
          esc(label) +
          "</span></div>",
      );
      this.items.set(key, item);
      this.root.appendChild(item);
    }
    anchor.insertAdjacentElement("afterend", this.root);
  }

  private setState(index: number, state: string): void {
    const key = STAGES[index][0];
    const item = this.items.get(key);
    if (!item) return;
    item.dataset.state = state;
    const mark = item.querySelector<HTMLElement>(".stage-mark");
    if (mark) mark.textContent = MARKS[state];
  }

  private syncValue(): void {
    let done = 0;
    for (const [key] of STAGES) if (this.items.get(key)?.dataset.state === "done") done += 1;
    this.root.setAttribute("aria-valuenow", String(done));
  }

  // Arriving at a stage settles every earlier one: the previously active stage
  // finished, and anything still pending before it was skipped by the server.
  advance(stage: string): void {
    const index = STAGES.findIndex(([key]) => key === stage);
    if (index < 0 || index <= this.activeIndex) return;
    for (let i = 0; i < index; i++) {
      const state = this.items.get(STAGES[i][0])?.dataset.state;
      if (state === "active") this.setState(i, "done");
      else if (state === "pending") this.setState(i, "skipped");
    }
    this.setState(index, "active");
    this.activeIndex = index;
    this.root.setAttribute("aria-valuetext", STAGES[index][1] + " — step " + (index + 1) + " of " + STAGES.length);
    this.syncValue();
  }

  finish(): void {
    for (let i = 0; i < STAGES.length; i++) {
      const state = this.items.get(STAGES[i][0])?.dataset.state;
      if (state === "active") this.setState(i, "done");
      else if (state === "pending") this.setState(i, "skipped");
    }
    this.activeIndex = STAGES.length;
    this.root.removeAttribute("aria-valuetext");
    this.syncValue();
  }

  // The failed stage keeps the detail inline; later stages stay pending because
  // the server never reached them. A failure before any stage started (a plain
  // HTTP error) has nothing honest to point at, so the checklist goes away.
  fail(detail: string): void {
    if (this.activeIndex < 0 || this.activeIndex >= STAGES.length) {
      this.remove();
      return;
    }
    this.setState(this.activeIndex, "failed");
    const item = this.items.get(STAGES[this.activeIndex][0]);
    item?.appendChild(el('<span class="stage-detail">' + esc(detail) + "</span>"));
    this.root.removeAttribute("aria-valuetext");
    this.syncValue();
  }

  remove(): void {
    this.root.remove();
  }
}

export function wireDropzone(
  zone: HTMLElement,
  input: HTMLInputElement,
  status: HTMLElement,
  onDone?: (result: UploadResult) => void,
): void {
  let dragDepth = 0;
  let checklist: StageChecklist | null = null;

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
    // A failed checklist is left on screen; clear it when the next try starts.
    checklist?.remove();
    const stages = new StageChecklist(status);
    checklist = stages;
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
              const stage = stageName(payload);
              if (stage) stages.advance(stage);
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
      stages.finish();
      statusLine(status, "Added " + file.name + " · " + data.chunks + " searchable chunks", "success");
      // Let the completed checklist paint before it goes away.
      setTimeout(() => {
        if (checklist === stages) {
          stages.remove();
          checklist = null;
        }
      }, 600);
      onDone?.(data);
    } catch (error: unknown) {
      const message = error instanceof Error ? error.message : String(error);
      stages.fail(message);
      statusLine(status, "Upload failed: " + message, "error");
    } finally {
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
