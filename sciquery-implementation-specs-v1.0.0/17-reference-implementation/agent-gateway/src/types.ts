export interface GenerateRequest {
  request_id: string;
  system_prompt: string;
  user_prompt: string;
  timeout_ms?: number;
}

export interface GenerateResponse {
  request_id: string;
  provider: "fake" | "pi-acp";
  model: string | null;
  text: string;
  usage: Record<string, number> | null;
  duration_ms: number;
  protocol_events: number;
}

export interface JsonRpcRequest {
  jsonrpc: "2.0";
  id: number | string;
  method: string;
  params?: unknown;
}

export interface JsonRpcNotification {
  jsonrpc: "2.0";
  method: string;
  params?: unknown;
}

export interface JsonRpcResponse {
  jsonrpc: "2.0";
  id: number | string;
  result?: unknown;
  error?: {code: number; message: string; data?: unknown};
}

export type JsonRpcMessage = JsonRpcRequest | JsonRpcNotification | JsonRpcResponse;
