import {spawn, type ChildProcessWithoutNullStreams} from "node:child_process";
import {createInterface} from "node:readline";
import {EventEmitter} from "node:events";
import type {JsonRpcMessage, JsonRpcRequest, JsonRpcResponse} from "./types.js";

interface Pending {
  resolve: (value: unknown) => void;
  reject: (reason: Error) => void;
  timer: NodeJS.Timeout;
}

export class AcpClient extends EventEmitter {
  readonly #command: string;
  readonly #args: string[];
  readonly #cwd: string;
  #child: ChildProcessWithoutNullStreams | null = null;
  #nextId = 1;
  #pending = new Map<number | string, Pending>();
  eventCount = 0;
  stderrTail: string[] = [];

  constructor(command: string, args: string[], cwd: string) {
    super();
    this.#command = command;
    this.#args = args;
    this.#cwd = cwd;
  }

  start(): void {
    if (this.#child !== null) throw new Error("ACP client already started");
    const child = spawn(this.#command, this.#args, {
      cwd: this.#cwd,
      stdio: ["pipe", "pipe", "pipe"],
      shell: false,
      env: {...process.env, NO_COLOR: "1"},
    });
    this.#child = child;
    const lines = createInterface({input: child.stdout, crlfDelay: Infinity});
    lines.on("line", (line) => this.#onLine(line));
    child.stderr.setEncoding("utf8");
    child.stderr.on("data", (chunk: string) => {
      this.stderrTail.push(chunk.slice(-4096));
      this.stderrTail = this.stderrTail.slice(-20);
    });
    child.once("error", (error) => this.#failAll(error));
    child.once("exit", (code, signal) => {
      this.#failAll(new Error(`pi-acp exited code=${String(code)} signal=${String(signal)}`));
      this.emit("exit", {code, signal});
    });
  }

  async request(method: string, params: unknown, timeoutMs: number): Promise<unknown> {
    const id = this.#nextId++;
    const message: JsonRpcRequest = {jsonrpc: "2.0", id, method, params};
    const promise = new Promise<unknown>((resolve, reject) => {
      const timer = setTimeout(() => {
        this.#pending.delete(id);
        reject(new Error(`ACP request timed out: ${method}`));
      }, timeoutMs);
      timer.unref();
      this.#pending.set(id, {resolve, reject, timer});
    });
    this.#send(message);
    return promise;
  }

  notify(method: string, params: unknown): void {
    this.#send({jsonrpc: "2.0", method, params});
  }

  async close(graceMs = 1_000): Promise<void> {
    const child = this.#child;
    this.#child = null;
    if (child === null || child.exitCode !== null) return;
    child.kill("SIGTERM");
    await Promise.race([
      new Promise<void>((resolve) => child.once("exit", () => resolve())),
      new Promise<void>((resolve) => setTimeout(resolve, graceMs)),
    ]);
    if (child.exitCode === null) child.kill("SIGKILL");
  }

  #send(message: JsonRpcMessage): void {
    if (this.#child === null || this.#child.stdin.destroyed) throw new Error("ACP process is unavailable");
    this.#child.stdin.write(`${JSON.stringify(message)}\n`);
  }

  #onLine(line: string): void {
    if (line.trim() === "") return;
    this.eventCount += 1;
    let message: JsonRpcMessage;
    try {
      message = JSON.parse(line) as JsonRpcMessage;
    } catch {
      this.emit("protocolError", new Error("ACP emitted non-JSON stdout"));
      return;
    }
    if ("id" in message && ("result" in message || "error" in message)) {
      const response = message as JsonRpcResponse;
      const pending = this.#pending.get(response.id);
      if (pending === undefined) return;
      this.#pending.delete(response.id);
      clearTimeout(pending.timer);
      if (response.error !== undefined) pending.reject(new Error(`ACP ${response.error.code}: ${response.error.message}`));
      else pending.resolve(response.result);
      return;
    }
    if ("id" in message && "method" in message) {
      // The gateway grants no tool/terminal/filesystem permissions. ACP response
      // details are version-sensitive; JSON-RPC errors fail closed and are covered
      // by compatibility fixtures for the pinned deployment versions.
      this.#send({
        jsonrpc: "2.0",
        id: message.id,
        error: {code: -32001, message: "Permission denied by SciQuery agent policy"},
      });
      this.emit("clientRequestDenied", message);
      return;
    }
    this.emit("notification", message);
  }

  #failAll(error: Error): void {
    for (const pending of this.#pending.values()) {
      clearTimeout(pending.timer);
      pending.reject(error);
    }
    this.#pending.clear();
  }
}
