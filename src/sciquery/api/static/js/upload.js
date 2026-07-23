// Drag-drop / file-pick PDF upload.
import { statusLine } from "./dom.js";
function uploadResult(value) {
    if (!value || typeof value !== "object")
        return null;
    if (!("paper_id" in value) || typeof value.paper_id !== "string")
        return null;
    if (!("chunks" in value) || typeof value.chunks !== "number")
        return null;
    return { paper_id: value.paper_id, chunks: value.chunks };
}
function responseDetail(value) {
    return value && typeof value === "object" && "detail" in value && typeof value.detail === "string"
        ? value.detail : null;
}
export function wireDropzone(zone, input, status, onDone) {
    let dragDepth = 0;
    async function upload(file) {
        if (!file)
            return;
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
        statusLine(status, "Ingesting " + file.name + "…");
        const body = new FormData();
        body.append("file", file, file.name);
        try {
            const res = await fetch("/ingest/upload", { method: "POST", body });
            let raw = null;
            try {
                raw = await res.json();
            }
            catch { /* non-JSON */ }
            if (!res.ok)
                throw new Error(responseDetail(raw) || res.status + " " + res.statusText);
            const data = uploadResult(raw);
            if (!data)
                throw new Error("The server returned an invalid upload response.");
            statusLine(status, "Added " + file.name + " · " + data.chunks + " searchable chunks", "success");
            onDone?.(data);
        }
        catch (error) {
            const message = error instanceof Error ? error.message : String(error);
            statusLine(status, "Upload failed: " + message, "error");
        }
        finally {
            zone.classList.remove("uploading", "dragging");
            zone.removeAttribute("aria-busy");
            input.disabled = false;
            input.value = "";
        }
    }
    input.addEventListener("change", () => upload(input.files?.[0]));
    zone.addEventListener("keydown", (event) => {
        if ((event.key === "Enter" || event.key === " ") && !input.disabled) {
            event.preventDefault();
            input.click();
        }
    });
    zone.addEventListener("dragenter", (event) => {
        event.preventDefault();
        dragDepth += 1;
        if (!zone.classList.contains("uploading"))
            zone.classList.add("dragging");
    });
    zone.addEventListener("dragover", (event) => event.preventDefault());
    zone.addEventListener("dragleave", (event) => {
        event.preventDefault();
        dragDepth = Math.max(0, dragDepth - 1);
        if (dragDepth === 0)
            zone.classList.remove("dragging");
    });
    zone.addEventListener("drop", (event) => {
        event.preventDefault();
        dragDepth = 0;
        zone.classList.remove("dragging");
        if (!zone.classList.contains("uploading"))
            upload(event.dataTransfer?.files[0]);
    });
}
