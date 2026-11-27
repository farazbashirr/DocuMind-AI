import { ExternalLink, RotateCcw, Trash2 } from "lucide-react";
import { useState } from "react";

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { documentFileUrl } from "@/lib/apiClient";
import { formatBytes, formatDateTime } from "@/lib/utils";
import type { DocumentOut } from "@/types/api";

import { useDeleteDocument, useRetryDocument } from "../hooks";
import { DocumentStatusBadge } from "./document-status-badge";

interface DocumentDetailDialogProps {
  document: DocumentOut | null;
  onOpenChange: (open: boolean) => void;
}

function DetailRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-baseline justify-between gap-4 py-1.5">
      <dt className="text-xs text-muted-foreground">{label}</dt>
      <dd className="text-right text-xs font-medium">{value}</dd>
    </div>
  );
}

export function DocumentDetailDialog({ document, onOpenChange }: DocumentDetailDialogProps) {
  const [confirming, setConfirming] = useState(false);
  const deleteMutation = useDeleteDocument();
  const retryMutation = useRetryDocument();

  const close = (open: boolean) => {
    if (!open) setConfirming(false);
    onOpenChange(open);
  };

  return (
    <Dialog open={Boolean(document)} onOpenChange={close}>
      <DialogContent>
        {document && (
          <>
            <DialogHeader>
              <DialogTitle className="pr-6 text-base">{document.filename}</DialogTitle>
              <DialogDescription className="flex items-center gap-2">
                <DocumentStatusBadge status={document.status} />
                <span>{formatBytes(document.size_bytes)}</span>
              </DialogDescription>
            </DialogHeader>

            <dl className="divide-y divide-border rounded-lg border px-3">
              <DetailRow label="Pages" value={document.page_count?.toString() ?? "—"} />
              <DetailRow label="Chunks" value={document.chunk_count?.toString() ?? "—"} />
              <DetailRow label="Uploaded" value={formatDateTime(document.created_at)} />
              <DetailRow
                label="Indexed"
                value={document.indexed_at ? formatDateTime(document.indexed_at) : "—"}
              />
            </dl>

            {document.status === "failed" && (
              <div className="rounded-lg border border-destructive/30 bg-destructive/5 px-3 py-2 text-xs text-destructive">
                <p className="font-medium">
                  {document.error_code ? document.error_code.replaceAll("_", " ") : "Failed"}
                </p>
                <p className="mt-1 text-destructive/90">{document.error_message}</p>
              </div>
            )}

            {(deleteMutation.isError || retryMutation.isError) && (
              <p className="text-xs text-destructive">
                {deleteMutation.error?.message ?? retryMutation.error?.message}
              </p>
            )}

            <DialogFooter className="flex-wrap gap-2 sm:justify-between">
              <div className="flex gap-2">
                <Button variant="outline" size="sm" asChild>
                  <a
                    href={documentFileUrl(document.id)}
                    target="_blank"
                    rel="noreferrer noopener"
                  >
                    <ExternalLink /> Open PDF
                  </a>
                </Button>
                {document.status === "failed" && (
                  <Button
                    variant="secondary"
                    size="sm"
                    disabled={retryMutation.isPending}
                    onClick={() => retryMutation.mutate(document.id)}
                  >
                    <RotateCcw /> Retry
                  </Button>
                )}
              </div>
              <div className="flex gap-2">
                {confirming ? (
                  <>
                    <Button variant="ghost" size="sm" onClick={() => setConfirming(false)}>
                      Cancel
                    </Button>
                    <Button
                      variant="destructive"
                      size="sm"
                      disabled={deleteMutation.isPending}
                      onClick={() => {
                        deleteMutation.mutate(document.id, {
                          onSuccess: () => close(false),
                        });
                      }}
                    >
                      <Trash2 /> Confirm delete
                    </Button>
                  </>
                ) : (
                  <Button variant="ghost" size="sm" onClick={() => setConfirming(true)}>
                    <Trash2 /> Delete
                  </Button>
                )}
              </div>
            </DialogFooter>
          </>
        )}
      </DialogContent>
    </Dialog>
  );
}
