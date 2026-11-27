import { apiFetch, uploadDocument } from "@/lib/apiClient";
import type { DocumentListOut, DocumentOut, DocumentStatus } from "@/types/api";

export interface DocumentListParams {
  status?: DocumentStatus;
  q?: string;
  limit?: number;
  offset?: number;
}

export function listDocuments(params: DocumentListParams = {}): Promise<DocumentListOut> {
  const search = new URLSearchParams();
  if (params.status) search.set("status", params.status);
  if (params.q?.trim()) search.set("q", params.q.trim());
  if (params.limit !== undefined) search.set("limit", String(params.limit));
  if (params.offset !== undefined) search.set("offset", String(params.offset));
  const query = search.toString();
  return apiFetch<DocumentListOut>(`/documents${query ? `?${query}` : ""}`);
}

export function getDocument(documentId: string): Promise<DocumentOut> {
  return apiFetch<DocumentOut>(`/documents/${encodeURIComponent(documentId)}`);
}

export function deleteDocument(documentId: string): Promise<void> {
  return apiFetch<void>(`/documents/${encodeURIComponent(documentId)}`, { method: "DELETE" });
}

export function retryDocument(documentId: string): Promise<DocumentOut> {
  return apiFetch<DocumentOut>(`/documents/${encodeURIComponent(documentId)}/retry`, {
    method: "POST",
  });
}

export { uploadDocument };
