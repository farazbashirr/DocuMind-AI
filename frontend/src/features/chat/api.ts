import { API_BASE, ApiError, toApiError } from "@/lib/apiClient";
import { parseSse } from "@/lib/sse";
import type { Citation, Usage } from "@/types/api";

export interface ChatRequestPayload {
  question: string;
  document_ids?: string[] | null;
  conversation_id?: string | null;
  top_k?: number;
}

export type ChatStreamEvent =
  | { type: "meta"; conversationId: string; messageId: string }
  | { type: "sources"; citations: Citation[] }
  | { type: "token"; delta: string }
  | { type: "done"; usage: Usage; latencyMs: number; model: string | null }
  | { type: "error"; code: string; message: string };

interface RawMeta {
  conversation_id: string;
  message_id: string;
}

/**
 * Opens the SSE endpoint and yields typed events. Validation failures are raised
 * before the stream starts, so they surface as regular `ApiError`s.
 */
export async function* streamChat(
  payload: ChatRequestPayload,
  signal?: AbortSignal,
): AsyncGenerator<ChatStreamEvent> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}/chat/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify(payload),
      signal,
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new ApiError(0, "network_error", "Could not reach the server. Is the API running?");
  }

  if (!response.ok) throw await toApiError(response);
  if (!response.body) {
    throw new ApiError(0, "stream_error", "The server did not return an event stream.");
  }

  for await (const event of parseSse(response.body, signal)) {
    const data = event.data as Record<string, unknown> | null;
    switch (event.event) {
      case "meta": {
        const meta = data as unknown as RawMeta;
        yield {
          type: "meta",
          conversationId: meta.conversation_id,
          messageId: meta.message_id,
        };
        break;
      }
      case "sources":
        yield { type: "sources", citations: (data?.citations as Citation[]) ?? [] };
        break;
      case "token":
        yield { type: "token", delta: String(data?.delta ?? "") };
        break;
      case "done":
        yield {
          type: "done",
          usage: (data?.usage as Usage) ?? { prompt_tokens: null, completion_tokens: null },
          latencyMs: Number(data?.latency_ms ?? 0),
          model: (data?.model as string | null) ?? null,
        };
        break;
      case "error":
        yield {
          type: "error",
          code: String(data?.code ?? "stream_error"),
          message: String(data?.message ?? "The answer stream failed."),
        };
        break;
      default:
        break;
    }
  }
}
