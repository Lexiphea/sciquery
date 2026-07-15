import {mkdirSync, realpathSync} from "node:fs";
import {resolve} from "node:path";

export interface Config {
  host: string;
  port: number;
  token: string;
  fake: boolean;
  maxBodyBytes: number;
  requestTimeoutMs: number;
  maxConcurrency: number;
  workRoot: string;
  piAcpCommand: string;
  piAcpArgs: string[];
  protocolVersion: number;
}

function integer(name: string, fallback: number, min: number, max: number): number {
  const raw = process.env[name];
  const value = raw === undefined ? fallback : Number(raw);
  if (!Number.isInteger(value) || value < min || value > max) {
    throw new Error(`${name} must be an integer in [${min}, ${max}]`);
  }
  return value;
}

function boolean(name: string, fallback: boolean): boolean {
  const raw = process.env[name];
  if (raw === undefined) return fallback;
  if (raw === "true") return true;
  if (raw === "false") return false;
  throw new Error(`${name} must be true or false`);
}

function jsonStringArray(name: string, fallback: string[]): string[] {
  const raw = process.env[name];
  if (raw === undefined) return fallback;
  const value: unknown = JSON.parse(raw);
  if (!Array.isArray(value) || !value.every((item) => typeof item === "string")) {
    throw new Error(`${name} must be a JSON array of strings`);
  }
  return value;
}

function localHostOnly(host: string): void {
  const accepted = new Set(["127.0.0.1", "::1", "localhost"]);
  if (!accepted.has(host)) {
    throw new Error("AGENT_HOST must be loopback for the subscription-backed profile");
  }
}

export function loadConfig(): Config {
  const host = process.env.AGENT_HOST ?? "127.0.0.1";
  localHostOnly(host);
  const token = process.env.AGENT_GATEWAY_TOKEN ?? "";
  if (token.length < 32) throw new Error("AGENT_GATEWAY_TOKEN must contain at least 32 characters");
  const workRootInput = resolve(process.env.AGENT_WORK_ROOT ?? ".agent-work");
  mkdirSync(workRootInput, {recursive: true, mode: 0o700});
  const workRoot = realpathSync(workRootInput);
  return {
    host,
    port: integer("AGENT_PORT", 8787, 1, 65535),
    token,
    fake: boolean("AGENT_FAKE", true),
    maxBodyBytes: integer("AGENT_MAX_BODY_BYTES", 2_000_000, 1024, 10_000_000),
    requestTimeoutMs: integer("AGENT_REQUEST_TIMEOUT_MS", 120_000, 1_000, 600_000),
    maxConcurrency: integer("AGENT_MAX_CONCURRENCY", 1, 1, 4),
    workRoot,
    piAcpCommand: process.env.PI_ACP_COMMAND ?? "pi-acp",
    piAcpArgs: jsonStringArray("PI_ACP_ARGS_JSON", []),
    protocolVersion: integer("ACP_PROTOCOL_VERSION", 1, 1, 100),
  };
}
