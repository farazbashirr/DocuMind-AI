export interface Citation {
  index: number;
  document_id: string;
  filename: string;
  page: number;
  chunk_index: number;
  score: number;
  snippet: string;
}

export type DocumentStatus = "queued" | "processing" | "ready" | "failed" | "deleting";

export interface DocumentOut {
  id: string;
  filename: string;
  content_type: string;
  size_bytes: number;
  page_count: number | null;
  chunk_count: number | null;
  status: DocumentStatus;
  error_code: string | null;
  error_message: string | null;
  created_at: string;
  updated_at: string;
  indexed_at: string | null;
}

export interface DocumentListOut {
  items: DocumentOut[];
  total: number;
  limit: number;
  offset: number;
}

export interface Usage {
  prompt_tokens: number | null;
  completion_tokens: number | null;
}

export interface ChatResponse {
  conversation_id: string;
  message_id: string;
  answer: string;
  citations: Citation[];
  usage: Usage;
  latency_ms: number;
  model: string | null;
}

export interface MessageOut {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations: Citation[] | null;
  created_at: string;
}

export interface ConversationSummary {
  id: string;
  title: string;
  message_count: number;
  created_at: string;
  updated_at: string;
}

export interface ConversationListOut {
  items: ConversationSummary[];
  total: number;
  limit: number;
  offset: number;
}

export interface ConversationDetail {
  id: string;
  title: string;
  messages: MessageOut[];
  created_at: string;
  updated_at: string;
}

export interface ProblemDetail {
  type: string;
  title: string;
  status: number;
  code: string;
  detail: string;
  request_id?: string | null;
  errors?: Array<{ field: string; message: string; type: string }>;
  [key: string]: unknown;
}

export interface HealthResponse {
  status: string;
  version: string;
  environment: string;
}

export interface ReadyResponse {
  status: string;
  database: string;
  vector_store: string;
  openai_configured: boolean;
  documents_ready: number | null;
  vectors_indexed: number | null;
}

export interface ChatStreamMeta {
  conversation_id: string;
  message_id: string;
}

export interface ChatStreamSources {
  citations: Citation[];
}

export interface ChatStreamToken {
  delta: string;
}

export interface ChatStreamDone {
  usage: Usage;
  latency_ms: number;
  model: string | null;
}

export interface ChatStreamError {
  code: string;
  message: string;
}
