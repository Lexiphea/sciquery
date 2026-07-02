import assert from "node:assert/strict";
import test from "node:test";
import {validateGenerateRequest, ValidationError} from "../src/validate.js";

test("valid request is normalized", () => {
  const request = validateGenerateRequest({request_id: "abc", system_prompt: "s", user_prompt: "u", timeout_ms: 1000});
  assert.equal(request.request_id, "abc");
  assert.equal(request.timeout_ms, 1000);
});

test("unknown fields fail closed", () => {
  assert.throws(
    () => validateGenerateRequest({request_id: "abc", system_prompt: "s", user_prompt: "u", tools: ["shell"]}),
    ValidationError,
  );
});

test("oversized prompt is rejected", () => {
  assert.throws(
    () => validateGenerateRequest({request_id: "abc", system_prompt: "s", user_prompt: "u".repeat(1_500_001)}),
    ValidationError,
  );
});
