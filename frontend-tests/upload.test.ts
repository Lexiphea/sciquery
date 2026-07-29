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
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(Response.json({ paper_id: "paper-1", chunks: 7 })));
    const onDone = vi.fn<(result: UploadResult) => void>();
    const { zone, input, status } = setup(onDone);
    choose(input, new File(["%PDF"], "study.pdf", { type: "application/pdf" }));
    await vi.waitFor(() => expect(onDone).toHaveBeenCalledWith({ paper_id: "paper-1", chunks: 7 }));
    expect(status.textContent).toBe("Added study.pdf · 7 searchable chunks");
    expect(status.className).toContain("success");
    expect(zone.hasAttribute("aria-busy")).toBe(false);
    expect(input.disabled).toBe(false);
  });
});
