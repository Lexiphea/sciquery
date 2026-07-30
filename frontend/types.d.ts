export type JsonPrimitive = string | number | boolean | null;
export type JsonValue = JsonPrimitive | JsonValue[] | { [key: string]: JsonValue };

export interface PaperSummary {
  paper_id: string;
  title: string;
  authors?: string[] | null;
  year?: number | null;
  venue?: string | null;
  source?: string | null;
  doi?: string | null;
  arxiv_id?: string | null;
}

export interface UploadResult {
  paper_id: string;
  chunks: number;
}

export interface Metadata {
  authors?: string[] | null;
  year?: number | string | null;
  venue?: string | null;
  source?: string | null;
}
