import {mkdtemp, rm} from "node:fs/promises";
import {join} from "node:path";
import {performance} from "node:perf_hooks";
import type {Config} from "./config.js";
import {AcpClient} from "./acp-client.js";
import {extractTextFromAcpUpdate} from "./text-extractor.js";
import type {GenerateRequest, GenerateResponse, JsonRpcNotification} from "./types.js";

export async function generateFake(request: GenerateRequest): Promise<GenerateResponse> {
  const started = performance.now();
  const text = JSON.stringify({
    schema_version: "1.0",
    answer: "This is deterministic fake synthesis output for scaffold and CI use.",
    claims: [],
    limitations: ["No live language model was called."],
  });
  return {
    request_id: request.request_id,
    provider: "fake",
    model: "deterministic-fixture",
    text,
    usage: null,
    duration_ms: Math.round(performance.now() - started),
    protocol_events: 0,
  };
}

function sessionIdFrom(result: unknown): string {
  if (typeof result !== "object" || result === null) throw new Error("ACP session/new returned no object");
  const object = result as Record<string, unknown>;
  const value = object.sessionId ?? object.session_id ?? object.id;
  if (typeof value !== "string" || value === "") throw new Error("ACP session/new returned no session id");
  return value;
}

export async function generateLive(request: GenerateRequest, config: Config): Promise<GenerateResponse> {
  const started = performance.now();
  const workDir = await mkdtemp(join(config.workRoot, "request-"));
  const client = new AcpClient(config.piAcpCommand, config.piAcpArgs, workDir);
  const textChunks: string[] = [];
  client.on("notification", (message: JsonRpcNotification) => {
    if (message.method === "session/update" || message.method.endsWith("/update")) {
      textChunks.push(...extractTextFromAcpUpdate(message.params));
    }
  });
  client.start();
  const timeout = Math.min(request.timeout_ms ?? config.requestTimeoutMs, config.requestTimeoutMs);
  try {
    await client.request(
      "initialize",
      {
        protocolVersion: config.protocolVersion,
        clientInfo: {name: "sciquery-agent-gateway", version: "0.1.0"},
        clientCapabilities: {fs: {readTextFile: false, writeTextFile: false}, terminal: false},
      },
      Math.min(timeout, 15_000),
    );
    const session = await client.request(
      "session/new",
      {cwd: workDir, mcpServers: []},
      Math.min(timeout, 15_000),
    );
    const sessionId = sessionIdFrom(session);
    const prompt = [
      {type: "text", text: request.system_prompt},
      {type: "text", text: request.user_prompt},
    ];
    const result = await client.request("session/prompt", {sessionId, prompt}, timeout);
    textChunks.push(...extractTextFromAcpUpdate(result));
    const text = textChunks.join("");
    if (text.trim() === "") {
      throw new Error(`ACP returned no text; stderr tail: ${client.stderrTail.join("").slice(-2000)}`);
    }
    return {
      request_id: request.request_id,
      provider: "pi-acp",
      model: null,
      text,
      usage: null,
      duration_ms: Math.round(performance.now() - started),
      protocol_events: client.eventCount,
    };
  } finally {
    await client.close();
    await rm(workDir, {recursive: true, force: true});
  }
}
