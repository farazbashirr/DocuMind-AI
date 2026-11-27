import { FileUp, Loader2, UploadCloud, X } from "lucide-react";
import { useRef, useState, type ChangeEvent, type DragEvent } from "react";

import { Button } from "@/components/ui/button";
import { cn, formatBytes } from "@/lib/utils";

import { useDocumentUploads } from "../hooks";

export function UploadDropzone() {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [rejected, setRejected] = useState<string | null>(null);
  const { uploads, isUploading, upload, cancel, dismiss } = useDocumentUploads();

  const accept = (files: FileList | null) => {
    if (!files || files.length === 0) return;
    const pdfs: File[] = [];
    for (const file of Array.from(files)) {
      if (!file.name.toLowerCase().endsWith(".pdf")) {
        setRejected("Only PDF files are supported.");
        continue;
      }
      pdfs.push(file);
    }
    if (pdfs.length > 0) {
      setRejected(null);
      void upload(pdfs);
    }
  };

  const onDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragging(false);
    accept(event.dataTransfer.files);
  };

  const onInput = (event: ChangeEvent<HTMLInputElement>) => {
    accept(event.target.files);
    event.target.value = "";
  };

  return (
    <div className="space-y-3">
      <div
        role="button"
        tabIndex={0}
        aria-label="Upload PDF documents"
        onClick={() => inputRef.current?.click()}
        onKeyDown={(event) => {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            inputRef.current?.click();
          }
        }}
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        className={cn(
          "flex cursor-pointer flex-col items-center justify-center gap-2 rounded-xl border border-dashed px-6 py-8 text-center transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
          dragging
            ? "border-primary bg-primary/5"
            : "border-border bg-card hover:border-primary/60 hover:bg-accent/40",
        )}
      >
        <span className="flex size-10 items-center justify-center rounded-full bg-primary/10 text-primary">
          <UploadCloud className="size-5" />
        </span>
        <p className="text-sm font-medium">
          Drop PDFs here or <span className="text-primary">browse</span>
        </p>
        <p className="text-xs text-muted-foreground">
          Text-based PDFs up to 25 MB. Scanned documents are not supported.
        </p>
        <input
          ref={inputRef}
          type="file"
          accept="application/pdf,.pdf"
          multiple
          className="hidden"
          onClick={(event) => event.stopPropagation()}
          onChange={onInput}
        />
      </div>

      {rejected && <p className="text-xs text-destructive">{rejected}</p>}

      {uploads.length > 0 && (
        <ul className="space-y-2">
          {uploads.map((item) => (
            <li
              key={item.key}
              className="flex items-center gap-3 rounded-lg border bg-card px-3 py-2"
            >
              <FileUp className="size-4 shrink-0 text-muted-foreground" />
              <div className="min-w-0 flex-1">
                <div className="flex items-center justify-between gap-2">
                  <p className="truncate text-xs font-medium">{item.name}</p>
                  <span className="shrink-0 text-[11px] text-muted-foreground">
                    {item.status === "uploading"
                      ? `${Math.round(item.progress * 100)}%`
                      : item.status === "queued"
                        ? "Queued"
                        : "Failed"}
                  </span>
                </div>
                {item.status === "uploading" ? (
                  <div className="mt-1.5 h-1 overflow-hidden rounded-full bg-muted">
                    <div
                      className="h-full rounded-full bg-primary transition-[width]"
                      style={{ width: `${Math.max(4, item.progress * 100)}%` }}
                    />
                  </div>
                ) : item.status === "queued" ? (
                  <p className="mt-0.5 text-[11px] text-muted-foreground">
                    {formatBytes(item.size)} · waiting for indexing
                  </p>
                ) : (
                  <p className="mt-0.5 text-[11px] text-destructive">{item.error}</p>
                )}
              </div>
              {item.status === "uploading" ? (
                <Button size="icon" variant="ghost" onClick={cancel} aria-label="Cancel upload">
                  <X className="size-4" />
                </Button>
              ) : (
                <Button
                  size="icon"
                  variant="ghost"
                  onClick={() => dismiss(item.key)}
                  aria-label="Dismiss"
                >
                  <X className="size-4" />
                </Button>
              )}
            </li>
          ))}
        </ul>
      )}

      {isUploading && (
        <p className="flex items-center gap-2 text-xs text-muted-foreground">
          <Loader2 className="size-3 animate-spin" /> Uploading…
        </p>
      )}
    </div>
  );
}
