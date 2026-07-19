// Drag-drop / file-pick PDF upload to POST /ingest/upload (multipart, field
// "file"). Used by the Read library footer and the Ask "Grow the corpus" fold.

import { statusLine } from "./dom.js";

export function wireDropzone(zone, input, status, onDone) {
  let dragDepth = 0;

  async function upload(file) {
    if (!file) return;
    const isPdf = file.type === "application/pdf" || /\.pdf$/i.test(file.name);
    if (!isPdf) { statusLine(status, "Choose a PDF file.", "error"); return; }
    if (file.size > 50 * 1024 * 1024) { statusLine(status, "That PDF is larger than 50 MB.", "error"); return; }
    zone.classList.add("uploading");
    zone.setAttribute("aria-busy", "true");
    input.disabled = true;
    statusLine(status, "Ingesting " + file.name + "…");
    const body = new FormData();
    body.append("file", file, file.name);
    try {
      const res = await fetch("/ingest/upload", { method: "POST", body });
      let data = null;
      try { data = await res.json(); } catch { /* non-JSON */ }
      if (!res.ok) throw new Error((data && data.detail) || res.status + " " + res.statusText);
      statusLine(status, "Added " + file.name + " · " + data.chunks + " searchable chunks", "success");
      if (onDone) onDone(data);
    } catch (e) {
      statusLine(status, "Upload failed: " + e.message, "error");
    } finally {
      zone.classList.remove("uploading", "dragging");
      zone.removeAttribute("aria-busy");
      input.disabled = false;
      input.value = "";
    }
  }

  input.addEventListener("change", () => upload(input.files[0]));
  zone.addEventListener("keydown", (e) => {
    if ((e.key === "Enter" || e.key === " ") && !input.disabled) { e.preventDefault(); input.click(); }
  });
  zone.addEventListener("dragenter", (e) => {
    e.preventDefault();
    dragDepth += 1;
    if (!zone.classList.contains("uploading")) zone.classList.add("dragging");
  });
  zone.addEventListener("dragover", (e) => e.preventDefault());
  zone.addEventListener("dragleave", (e) => {
    e.preventDefault();
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) zone.classList.remove("dragging");
  });
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    dragDepth = 0;
    zone.classList.remove("dragging");
    if (!zone.classList.contains("uploading") && e.dataTransfer) upload(e.dataTransfer.files[0]);
  });
}
