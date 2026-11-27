import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useCallback, useRef, useState } from "react";

import { isApiError } from "@/lib/apiClient";

import {
  deleteDocument,
  listDocuments,
  retryDocument,
  uploadDocument,
  type DocumentListParams,
} from "./api";

export const documentKeys = {
  all: ["documents"] as const,
  list: (params: DocumentListParams) => ["documents", "list", params] as const,
  detail: (id: string) => ["documents", "detail", id] as const,
};

const ACTIVE_STATUSES = new Set(["queued", "processing", "deleting"]);

export function useDocuments(params: DocumentListParams) {
  return useQuery({
    queryKey: documentKeys.list(params),
    queryFn: () => listDocuments(params),
    // Poll while the ingestion worker is still processing documents.
    refetchInterval: (query) => {
      const data = query.state.data;
      const active = data?.items.some((item) => ACTIVE_STATUSES.has(item.status));
      return active ? 2000 : false;
    },
    refetchIntervalInBackground: false,
    staleTime: 5_000,
  });
}

export function useDeleteDocument() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: deleteDocument,
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: documentKeys.all });
    },
  });
}

export function useRetryDocument() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: retryDocument,
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: documentKeys.all });
    },
  });
}

export type UploadStatus = "uploading" | "queued" | "error";

export interface UploadItem {
  key: string;
  name: string;
  size: number;
  progress: number;
  status: UploadStatus;
  error: string | null;
}

let uploadSequence = 0;

/** Sequential upload queue with per-file progress and a single abort handle. */
export function useDocumentUploads() {
  const queryClient = useQueryClient();
  const [uploads, setUploads] = useState<UploadItem[]>([]);
  const [isUploading, setIsUploading] = useState(false);
  const abortRef = useRef<AbortController | null>(null);

  const patch = useCallback((key: string, update: Partial<UploadItem>) => {
    setUploads((current) =>
      current.map((item) => (item.key === key ? { ...item, ...update } : item)),
    );
  }, []);

  const upload = useCallback(
    async (files: File[]) => {
      if (files.length === 0 || isUploading) return;
      const controller = new AbortController();
      abortRef.current = controller;
      setIsUploading(true);

      const queue: UploadItem[] = files.map((file) => ({
        key: `upload-${++uploadSequence}`,
        name: file.name,
        size: file.size,
        progress: 0,
        status: "uploading",
        error: null,
      }));
      setUploads((current) => [...queue, ...current]);

      for (const [index, file] of files.entries()) {
        const item = queue[index];
        if (controller.signal.aborted) break;
        try {
          await uploadDocument(
            file,
            (fraction) => patch(item.key, { progress: fraction }),
            controller.signal,
          );
          patch(item.key, { progress: 1, status: "queued" });
        } catch (error) {
          if (error instanceof DOMException && error.name === "AbortError") {
            patch(item.key, { status: "error", error: "Upload cancelled." });
            break;
          }
          patch(item.key, {
            status: "error",
            error: isApiError(error) ? error.detail : "Upload failed.",
          });
        }
      }

      setIsUploading(false);
      abortRef.current = null;
      void queryClient.invalidateQueries({ queryKey: documentKeys.all });
    },
    [isUploading, patch, queryClient],
  );

  const cancel = useCallback(() => {
    abortRef.current?.abort();
  }, []);

  const dismiss = useCallback((key: string) => {
    setUploads((current) => current.filter((item) => item.key !== key));
  }, []);

  const clearFinished = useCallback(() => {
    setUploads((current) => current.filter((item) => item.status === "uploading"));
  }, []);

  return { uploads, isUploading, upload, cancel, dismiss, clearFinished };
}
