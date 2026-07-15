import assert from "node:assert/strict";
import test from "node:test";
import {extractTextFromAcpUpdate} from "../src/text-extractor.js";

test("extracts nested ACP-like text chunks", () => {
  const result = extractTextFromAcpUpdate({update: {sessionUpdate: "agent_message_chunk", content: {type: "text", text: "hello"}}});
  assert.deepEqual(result, ["hello"]);
});

test("does not collect arbitrary string metadata", () => {
  const result = extractTextFromAcpUpdate({method: "session/update", status: "running"});
  assert.deepEqual(result, []);
});
