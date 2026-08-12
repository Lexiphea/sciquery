import type { JsonValue } from "./types.js";

// API access. All endpoints are same-origin; JSON in, JSON out, except the
// SSE-over-fetch chat stream and the binary PDF fetch handled by pdf.js.

export class ApiError extends Error {
  status: number;

  constructor(message: string, status = 0) {
    super(message);
    this.status = status;
  }
}

export interface ApiOptions {
  method?: string;
  body?: JsonValue;
  signal?: AbortSignal;
}

function errorDetail(value: unknown): string | null {
  if (!value || typeof value !== "object" || !("detail" in value)) return null;
  const detail = value.detail;
  if (typeof detail === "string") return detail;
  if (!Array.isArray(detail)) return null;
  return detail
    .map((item) => {
      if (item && typeof item === "object" && "msg" in item && typeof item.msg === "string") return item.msg;
      return JSON.stringify(item);
    })
    .join("; ");
}

export async function api<T = unknown>(path: string, opts: ApiOptions = {}): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, {
      method: opts.method || "GET",
      headers: opts.body ? { "Content-Type": "application/json" } : undefined,
      body: opts.body ? JSON.stringify(opts.body) : undefined,
      signal: opts.signal,
    });
  } catch (error: unknown) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    const message = error instanceof Error ? error.message : String(error);
    throw new ApiError("Network error — is the API running? (" + message + ")");
  }
  let data: unknown = null;
  try {
    data = await res.json();
  } catch {
    /* non-JSON body */
  }
  if (!res.ok) throw new ApiError(errorDetail(data) || res.status + " " + res.statusText, res.status);
  return data as T;
}

const probeCache = new Map<string, Promise<boolean>>();
export function headOk(path: string): Promise<boolean> {
  const cached = probeCache.get(path);
  if (cached) return cached;
  const probe = (async () => {
    try {
      const res = await fetch(path, { headers: { Range: "bytes=0-0" } });
      if (res.body) res.body.cancel().catch(() => {});
      return res.ok;
    } catch {
      return false;
    }
  })();
  probeCache.set(path, probe);
  return probe;
}
export function forgetHead(path: string): void {
  probeCache.delete(path);
}

export async function sseStream<TPayload = unknown>(
  path: string,
  body: JsonValue | FormData | undefined,
  onEvent: (event: string, payload: TPayload) => void,
  signal?: AbortSignal,
): Promise<void> {
  const isForm = body instanceof FormData;
  const res = await fetch(path, {
    method: "POST",
    headers: body === undefined || isForm ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : isForm ? body : JSON.stringify(body),
    signal,
  });
  if (!res.ok) {
    let data: unknown = null;
    try {
      data = await res.json();
    } catch {
      /* not JSON */
    }
    throw new ApiError(errorDetail(data) || res.status + " " + res.statusText, res.status);
  }
  if (!res.body) throw new ApiError("Streaming is not supported by this browser.");

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const dispatch = (block: string): void => {
    let event = "message";
    const dataLines: string[] = [];
    for (const line of block.split(/\r?\n/)) {
      if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
    }
    if (!dataLines.length && event === "message") return;
    let payload: unknown = {};
    if (dataLines.length) {
      const raw = dataLines.join("\n");
      try {
        payload = JSON.parse(raw);
      } catch {
        payload = { raw };
      }
    }
    onEvent(event, payload as TPayload);
  };

  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let idx = buffer.search(/\r?\n\r?\n/);
    while (idx >= 0) {
      const block = buffer.slice(0, idx);
      buffer = buffer.slice(idx).replace(/^\r?\n\r?\n/, "");
      if (block.trim()) dispatch(block);
      idx = buffer.search(/\r?\n\r?\n/);
    }
  }
  if (buffer.trim()) dispatch(buffer);
}
