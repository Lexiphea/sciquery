// API access. All endpoints are same-origin; JSON in, JSON out, except the
// SSE-over-fetch chat stream and the binary PDF fetch handled by pdf.js.

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status || 0;
  }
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
  } catch (e) {
    if (e.name === "AbortError") throw e;
    throw new ApiError("Network error — is the API running? (" + e.message + ")");
  }
  let data = null;
  try { data = await res.json(); } catch { /* non-JSON body */ }
  if (!res.ok) {
    let detail = data && data.detail;
    if (Array.isArray(detail)) detail = detail.map((d) => d.msg || JSON.stringify(d)).join("; ");
    throw new ApiError(detail || res.status + " " + res.statusText, res.status);
  }
  return data;
}

const probeCache = new Map();
// Probe whether a resource exists (e.g. a paper's PDF) without downloading
// it. FastAPI GET routes reject HEAD with 405, so ask for a single byte.
export async function headOk(path) {
  if (probeCache.has(path)) return probeCache.get(path);
  let ok = false;
  try {
    const res = await fetch(path, { headers: { Range: "bytes=0-0" } });
    ok = res.ok; // 200 or 206
    if (res.body) res.body.cancel().catch(() => {});
  } catch { /* offline — treat as absent */ }
  probeCache.set(path, ok);
  return ok;
}
export function forgetHead(path) { probeCache.delete(path); }

// POST + parse an SSE response (`event: name\ndata: {...}\n\n`). EventSource
// cannot POST, so this reads the body stream directly. Calls onEvent(name,
// payload) for each event; resolves when the stream ends.
export async function sseStream(path, body, onEvent, signal) {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok) {
    let data = null;
    try { data = await res.json(); } catch { /* not JSON */ }
    throw new ApiError((data && data.detail) || res.status + " " + res.statusText, res.status);
  }
  if (!res.body) throw new ApiError("Streaming is not supported by this browser.");

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const dispatch = (block) => {
    let event = "message";
    const dataLines = [];
    for (const line of block.split(/\r?\n/)) {
      if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
    }
    if (!dataLines.length && event === "message") return;
    let payload = {};
    if (dataLines.length) {
      const raw = dataLines.join("\n");
      try { payload = JSON.parse(raw); } catch { payload = { raw }; }
    }
    onEvent(event, payload);
  };

  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buffer.search(/\r?\n\r?\n/)) >= 0) {
      const block = buffer.slice(0, idx);
      buffer = buffer.slice(idx).replace(/^\r?\n\r?\n/, "");
      if (block.trim()) dispatch(block);
    }
  }
  if (buffer.trim()) dispatch(buffer);
}
