function visit(value: unknown, output: string[]): void {
  if (typeof value === "string") return;
  if (Array.isArray(value)) {
    for (const item of value) visit(item, output);
    return;
  }
  if (typeof value !== "object" || value === null) return;
  const object = value as Record<string, unknown>;
  const kind = object.type ?? object.kind;
  const text = object.text ?? object.content;
  if ((kind === "text" || kind === "agent_message_chunk" || kind === "message") && typeof text === "string") {
    output.push(text);
  }
  for (const child of Object.values(object)) {
    visit(child, output);
  }
}

export function extractTextFromAcpUpdate(params: unknown): string[] {
  const output: string[] = [];
  visit(params, output);
  return output;
}
