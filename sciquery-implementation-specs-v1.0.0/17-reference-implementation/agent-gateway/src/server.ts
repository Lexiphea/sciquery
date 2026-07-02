import {timingSafeEqual} from "node:crypto";
import {createServer, type IncomingMessage, type ServerResponse} from "node:http";
import {loadConfig} from "./config.js";
import {generateFake, generateLive} from "./provider.js";
import {validateGenerateRequest, ValidationError} from "./validate.js";

const config = loadConfig();
let active = 0;
let shuttingDown = false;

function json(response: ServerResponse, status: number, body: unknown): void {
  const encoded = Buffer.from(JSON.stringify(body));
  response.writeHead(status, {
    "Content-Type": "application/json; charset=utf-8",
    "Content-Length": encoded.length,
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
  });
  response.end(encoded);
}

function authorized(request: IncomingMessage): boolean {
  const header = request.headers.authorization;
  if (header === undefined || !header.startsWith("Bearer ")) return false;
  const supplied = Buffer.from(header.slice("Bearer ".length));
  const expected = Buffer.from(config.token);
  return supplied.length === expected.length && timingSafeEqual(supplied, expected);
}

async function readJson(request: IncomingMessage): Promise<unknown> {
  const chunks: Buffer[] = [];
  let size = 0;
  for await (const chunk of request) {
    const buffer = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
    size += buffer.length;
    if (size > config.maxBodyBytes) throw new ValidationError("request body too large");
    chunks.push(buffer);
  }
  if (size === 0) throw new ValidationError("request body is required");
  try {
    return JSON.parse(Buffer.concat(chunks).toString("utf8")) as unknown;
  } catch {
    throw new ValidationError("invalid JSON");
  }
}

const server = createServer(async (request, response) => {
  response.setHeader("Connection", "close");
  if (request.method === "GET" && request.url === "/health/live") {
    json(response, 200, {status: "alive"});
    return;
  }
  if (request.method === "GET" && request.url === "/health/ready") {
    json(response, shuttingDown ? 503 : 200, {status: shuttingDown ? "draining" : "ready", fake: config.fake});
    return;
  }
  if (request.method !== "POST" || request.url !== "/v1/generate") {
    json(response, 404, {type: "not_found", detail: "route not found"});
    return;
  }
  if (!authorized(request)) {
    json(response, 401, {type: "unauthorized", detail: "valid bearer token required"});
    return;
  }
  if (active >= config.maxConcurrency) {
    json(response, 429, {type: "busy", detail: "agent gateway concurrency limit reached"});
    return;
  }
  active += 1;
  try {
    const body = validateGenerateRequest(await readJson(request));
    const result = config.fake ? await generateFake(body) : await generateLive(body, config);
    json(response, 200, result);
  } catch (error: unknown) {
    if (error instanceof ValidationError) {
      json(response, 400, {type: "invalid_request", detail: error.message});
    } else {
      const message = error instanceof Error ? error.message : "unknown error";
      console.error(JSON.stringify({event: "generation_failed", message}));
      json(response, 502, {type: "provider_failure", detail: "agent provider failed"});
    }
  } finally {
    active -= 1;
  }
});

server.requestTimeout = config.requestTimeoutMs + 5_000;
server.headersTimeout = 10_000;
server.keepAliveTimeout = 1_000;
server.maxHeadersCount = 64;
server.listen(config.port, config.host, () => {
  console.log(JSON.stringify({event: "gateway_started", host: config.host, port: config.port, fake: config.fake}));
});

function shutdown(signal: string): void {
  if (shuttingDown) return;
  shuttingDown = true;
  console.log(JSON.stringify({event: "gateway_shutdown", signal}));
  server.close(() => process.exit(0));
  setTimeout(() => process.exit(1), 10_000).unref();
}

process.on("SIGINT", () => shutdown("SIGINT"));
process.on("SIGTERM", () => shutdown("SIGTERM"));
