// API access. All endpoints are same-origin; JSON in, JSON out, except the
// SSE-over-fetch chat stream and the binary PDF fetch handled by pdf.js.
export class ApiError extends Error {
    status;
    constructor(message, status = 0) {
        super(message);
        this.status = status;
    }
}
function errorDetail(value) {
    if (!value || typeof value !== "object" || !("detail" in value))
        return null;
    const detail = value.detail;
    if (typeof detail === "string")
        return detail;
    if (!Array.isArray(detail))
        return null;
    return detail.map((item) => {
        if (item && typeof item === "object" && "msg" in item && typeof item.msg === "string")
            return item.msg;
        return JSON.stringify(item);
    }).join("; ");
}
export async function api(path, opts = {}) {
    let res;
    try {
        res = await fetch(path, {
            method: opts.method || "GET",
            headers: opts.body ? { "Content-Type": "application/json" } : undefined,
            body: opts.body ? JSON.stringify(opts.body) : undefined,
            signal: opts.signal,
        });
    }
    catch (error) {
        if (error instanceof DOMException && error.name === "AbortError")
            throw error;
        const message = error instanceof Error ? error.message : String(error);
        throw new ApiError("Network error — is the API running? (" + message + ")");
    }
    let data = null;
    try {
        data = await res.json();
    }
    catch { /* non-JSON body */ }
    if (!res.ok)
        throw new ApiError(errorDetail(data) || res.status + " " + res.statusText, res.status);
    return data;
}
const probeCache = new Map();
export async function headOk(path) {
    if (probeCache.has(path))
        return probeCache.get(path) ?? false;
    let ok = false;
    try {
        const res = await fetch(path, { headers: { Range: "bytes=0-0" } });
        ok = res.ok;
        if (res.body)
            res.body.cancel().catch(() => { });
    }
    catch { /* offline — treat as absent */ }
    probeCache.set(path, ok);
    return ok;
}
export function forgetHead(path) { probeCache.delete(path); }
export async function sseStream(path, body, onEvent, signal) {
    const res = await fetch(path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal,
    });
    if (!res.ok) {
        let data = null;
        try {
            data = await res.json();
        }
        catch { /* not JSON */ }
        throw new ApiError(errorDetail(data) || res.status + " " + res.statusText, res.status);
    }
    if (!res.body)
        throw new ApiError("Streaming is not supported by this browser.");
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    const dispatch = (block) => {
        let event = "message";
        const dataLines = [];
        for (const line of block.split(/\r?\n/)) {
            if (line.startsWith("event:"))
                event = line.slice(6).trim();
            else if (line.startsWith("data:"))
                dataLines.push(line.slice(5).trimStart());
        }
        if (!dataLines.length && event === "message")
            return;
        let payload = {};
        if (dataLines.length) {
            const raw = dataLines.join("\n");
            try {
                payload = JSON.parse(raw);
            }
            catch {
                payload = { raw };
            }
        }
        onEvent(event, payload);
    };
    for (;;) {
        const { done, value } = await reader.read();
        if (done)
            break;
        buffer += decoder.decode(value, { stream: true });
        let idx;
        while ((idx = buffer.search(/\r?\n\r?\n/)) >= 0) {
            const block = buffer.slice(0, idx);
            buffer = buffer.slice(idx).replace(/^\r?\n\r?\n/, "");
            if (block.trim())
                dispatch(block);
        }
    }
    if (buffer.trim())
        dispatch(buffer);
}
