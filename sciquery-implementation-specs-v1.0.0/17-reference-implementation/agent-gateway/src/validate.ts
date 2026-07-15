import type {GenerateRequest} from "./types.js";

export class ValidationError extends Error {}

export function validateGenerateRequest(value: unknown): GenerateRequest {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new ValidationError("request must be a JSON object");
  }
  const object = value as Record<string, unknown>;
  const allowed = new Set(["request_id", "system_prompt", "user_prompt", "timeout_ms"]);
  for (const key of Object.keys(object)) {
    if (!allowed.has(key)) throw new ValidationError(`unknown property: ${key}`);
  }
  const requestId = object.request_id;
  const systemPrompt = object.system_prompt;
  const userPrompt = object.user_prompt;
  const timeout = object.timeout_ms;
  if (typeof requestId !== "string" || requestId.length < 1 || requestId.length > 128) {
    throw new ValidationError("request_id must be 1..128 characters");
  }
  if (typeof systemPrompt !== "string" || systemPrompt.length < 1 || systemPrompt.length > 50_000) {
    throw new ValidationError("system_prompt must be 1..50000 characters");
  }
  if (typeof userPrompt !== "string" || userPrompt.length < 1 || userPrompt.length > 1_500_000) {
    throw new ValidationError("user_prompt must be 1..1500000 characters");
  }
  if (timeout !== undefined && (!Number.isInteger(timeout) || (timeout as number) < 1000 || (timeout as number) > 600000)) {
    throw new ValidationError("timeout_ms must be an integer in 1000..600000");
  }
  return {
    request_id: requestId,
    system_prompt: systemPrompt,
    user_prompt: userPrompt,
    ...(timeout === undefined ? {} : {timeout_ms: timeout as number}),
  };
}
