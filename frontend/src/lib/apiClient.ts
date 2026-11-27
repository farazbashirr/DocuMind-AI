import type { DocumentOut, ProblemDetail } from "@/types/api";

export const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? "/api/v1").replace(/\/$/, "");

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly detail: string;
  readonly payload: ProblemDetail | null;

  constructor(status: number, code: string, detail: string, payload: ProblemDetail | null = null) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.detail = detail;
    this.payload = payload;
  }
}

export function isApiError(error: unknown): error is ApiError {
  return error instanceof ApiError;
}

export async function toApiError(response: Response): Promise<ApiError> {
  let payload: ProblemDetail | null = null;
  try {
    payload = (await response.json()) as ProblemDetail;
  } catch {
    // Non-JSON error body; fall back to a generic message.
  }
  return new ApiError(
    response.status,
    payload?.code ?? "request_failed",
    payload?.detail ?? `Request failed with status ${response.status}.`,
    payload,
  );
}

export async function apiFetch<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  if (init.body && !(init.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, { ...init, headers });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new ApiError(0, "network_error", "Could not reach the server. Is the API running?");
  }

  if (!response.ok) throw await toApiError(response);
  if (response.status === 204) return undefined as T;
  // Successful responses can be intentionally empty (for example, a 202
  // deletion that was accepted but is still being cleaned up).
  const body = await response.text();
  if (!body.trim()) return undefined as T;
  return JSON.parse(body) as T;
}

/** Uploads with progress reporting; XHR is required for upload progress events. */
export function uploadDocument(
  file: File,
  onProgress: (fraction: number) => void,
  signal?: AbortSignal,
): Promise<DocumentOut> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_BASE}/documents`);
    xhr.responseType = "text";

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) onProgress(event.loaded / event.total);
    };

    xhr.onload = () => {
      let body: unknown = null;
      try {
        body = JSON.parse(xhr.responseText);
      } catch {
        // Empty or non-JSON response body.
      }
      if (xhr.status >= 200 && xhr.status < 300 && body) {
        resolve(body as DocumentOut);
        return;
      }
      const problem = body as ProblemDetail | null;
      reject(
        new ApiError(
          xhr.status,
          problem?.code ?? "upload_failed",
          problem?.detail ?? "Upload failed.",
          problem,
        ),
      );
    };

    xhr.onerror = () =>
      reject(new ApiError(0, "network_error", "Upload failed. Check your connection."));
    xhr.onabort = () => reject(new DOMException("Aborted", "AbortError"));

    const abort = () => xhr.abort();
    signal?.addEventListener("abort", abort, { once: true });
    xhr.onloadend = () => signal?.removeEventListener("abort", abort);

    const form = new FormData();
    form.append("file", file);
    xhr.send(form);
  });
}

export function documentFileUrl(documentId: string, page?: number): string {
  const base = `${API_BASE}/documents/${encodeURIComponent(documentId)}/file`;
  return page && page > 0 ? `${base}#page=${page}` : base;
}
