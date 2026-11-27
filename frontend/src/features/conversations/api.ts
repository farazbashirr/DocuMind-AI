import { apiFetch } from "@/lib/apiClient";
import type {
  ConversationDetail,
  ConversationListOut,
  ConversationSummary,
} from "@/types/api";

export function listConversations(limit = 50, offset = 0): Promise<ConversationListOut> {
  const search = new URLSearchParams({ limit: String(limit), offset: String(offset) });
  return apiFetch<ConversationListOut>(`/conversations?${search.toString()}`);
}

export function getConversation(conversationId: string): Promise<ConversationDetail> {
  return apiFetch<ConversationDetail>(`/conversations/${encodeURIComponent(conversationId)}`);
}

export function renameConversation(
  conversationId: string,
  title: string,
): Promise<ConversationSummary> {
  return apiFetch<ConversationSummary>(`/conversations/${encodeURIComponent(conversationId)}`, {
    method: "PATCH",
    body: JSON.stringify({ title }),
  });
}

export function deleteConversation(conversationId: string): Promise<void> {
  return apiFetch<void>(`/conversations/${encodeURIComponent(conversationId)}`, {
    method: "DELETE",
  });
}
