import { FileText, RefreshCw, Search } from "lucide-react";
import { useState } from "react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import { isApiError } from "@/lib/apiClient";
import { useDebouncedValue } from "@/lib/hooks";
import { cn, formatBytes, formatDate } from "@/lib/utils";
import type { DocumentOut, DocumentStatus } from "@/types/api";

import { DocumentDetailDialog } from "./components/document-detail-dialog";
import { DocumentStatusBadge } from "./components/document-status-badge";
import { UploadDropzone } from "./components/upload-dropzone";
import { useDocuments } from "./hooks";

const PAGE_SIZE = 20;

const FILTERS: Array<{ value: DocumentStatus | "all"; label: string }> = [
  { value: "all", label: "All" },
  { value: "ready", label: "Ready" },
  { value: "processing", label: "Processing" },
  { value: "queued", label: "Queued" },
  { value: "failed", label: "Failed" },
  { value: "deleting", label: "Deleting" },
];

export function DocumentsPage() {
  const [status, setStatus] = useState<DocumentStatus | "all">("all");
  const [search, setSearch] = useState("");
  const [offset, setOffset] = useState(0);
  const [selected, setSelected] = useState<DocumentOut | null>(null);

  const query = useDebouncedValue(search, 300);

  const { data, isLoading, isError, error, isFetching, refetch } = useDocuments({
    status: status === "all" ? undefined : status,
    q: query,
    limit: PAGE_SIZE,
    offset,
  });

  const items = data?.items ?? [];
  const total = data?.total ?? 0;
  const start = total === 0 ? 0 : offset + 1;
  const end = Math.min(offset + PAGE_SIZE, total);

  const currentSelected = selected
    ? (items.find((item) => item.id === selected.id) ?? selected)
    : null;

  return (
    <div className="scrollbar-thin h-full overflow-y-auto">
      <div className="mx-auto w-full max-w-6xl space-y-6 px-4 py-6 sm:px-6">
        <header className="space-y-1">
          <h1 className="text-xl font-semibold tracking-tight">Documents</h1>
          <p className="text-sm text-muted-foreground">
            Upload PDFs to index them, then ask questions grounded in their contents.
          </p>
        </header>

        <UploadDropzone />

        <section className="space-y-3">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div className="flex flex-wrap gap-1.5">
              {FILTERS.map((filter) => (
                <button
                  key={filter.value}
                  type="button"
                  onClick={() => {
                    setStatus(filter.value);
                    setOffset(0);
                  }}
                  className={cn(
                    "rounded-full border px-3 py-1 text-xs font-medium transition-colors",
                    status === filter.value
                      ? "border-primary bg-primary/10 text-primary"
                      : "border-border text-muted-foreground hover:bg-accent",
                  )}
                >
                  {filter.label}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-2">
              <div className="relative w-full sm:w-64">
                <Search className="pointer-events-none absolute left-2.5 top-1/2 size-4 -translate-y-1/2 text-muted-foreground" />
                <Input
                  value={search}
                  onChange={(event) => {
                    setSearch(event.target.value);
                    setOffset(0);
                  }}
                  placeholder="Search filenames…"
                  className="pl-8"
                  aria-label="Search documents"
                />
              </div>
              <Button
                variant="outline"
                size="icon"
                onClick={() => void refetch()}
                aria-label="Refresh documents"
                disabled={isFetching}
              >
                <RefreshCw className={isFetching ? "animate-spin" : undefined} />
              </Button>
            </div>
          </div>

          {isError && (
            <div className="rounded-lg border border-destructive/30 bg-destructive/5 p-4 text-sm text-destructive">
              {isApiError(error) ? error.detail : "Documents could not be loaded."}
            </div>
          )}

          <div className="overflow-hidden rounded-xl border bg-card">
            {isLoading ? (
              <div className="space-y-3 p-4">
                {Array.from({ length: 4 }).map((_, index) => (
                  <Skeleton key={index} className="h-12 w-full" />
                ))}
              </div>
            ) : items.length === 0 ? (
              <div className="flex flex-col items-center gap-2 px-6 py-14 text-center">
                <FileText className="size-8 text-muted-foreground/60" />
                <p className="text-sm font-medium">No documents yet</p>
                <p className="max-w-sm text-xs text-muted-foreground">
                  {query || status !== "all"
                    ? "No documents match the current filters."
                    : "Upload a PDF above to start building your research library."}
                </p>
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full min-w-[640px] text-sm">
                  <thead className="border-b bg-muted/40 text-left text-xs text-muted-foreground">
                    <tr>
                      <th className="px-4 py-2.5 font-medium">Name</th>
                      <th className="px-4 py-2.5 font-medium">Status</th>
                      <th className="px-4 py-2.5 font-medium">Pages</th>
                      <th className="px-4 py-2.5 font-medium">Size</th>
                      <th className="px-4 py-2.5 font-medium">Added</th>
                    </tr>
                  </thead>
                  <tbody>
                    {items.map((document) => (
                      <tr
                        key={document.id}
                        tabIndex={0}
                        onClick={() => setSelected(document)}
                        onKeyDown={(event) => {
                          if (event.key === "Enter") setSelected(document);
                        }}
                        className="cursor-pointer border-b last:border-0 hover:bg-accent/50 focus-visible:bg-accent/60 focus-visible:outline-none"
                      >
                        <td className="max-w-[280px] px-4 py-3">
                          <p className="truncate font-medium">{document.filename}</p>
                          {document.error_message && (
                            <p className="truncate text-[11px] text-destructive">
                              {document.error_message}
                            </p>
                          )}
                        </td>
                        <td className="px-4 py-3">
                          <DocumentStatusBadge status={document.status} />
                        </td>
                        <td className="px-4 py-3 text-muted-foreground">
                          {document.page_count ?? "—"}
                        </td>
                        <td className="px-4 py-3 text-muted-foreground">
                          {formatBytes(document.size_bytes)}
                        </td>
                        <td className="px-4 py-3 text-muted-foreground">
                          {formatDate(document.created_at)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          <div className="flex items-center justify-between text-xs text-muted-foreground">
            <span>
              {total === 0 ? "No results" : `Showing ${start}–${end} of ${total}`}
            </span>
            <div className="flex gap-2">
              <Button
                variant="outline"
                size="sm"
                disabled={offset === 0}
                onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
              >
                Previous
              </Button>
              <Button
                variant="outline"
                size="sm"
                disabled={end >= total}
                onClick={() => setOffset(offset + PAGE_SIZE)}
              >
                Next
              </Button>
            </div>
          </div>
        </section>
      </div>

      <DocumentDetailDialog
        document={currentSelected}
        onOpenChange={(open) => {
          if (!open) setSelected(null);
        }}
      />
    </div>
  );
}
