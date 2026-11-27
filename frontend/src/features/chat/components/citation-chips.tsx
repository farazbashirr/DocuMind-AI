import { FileText } from "lucide-react";

import { documentFileUrl } from "@/lib/apiClient";
import { cn } from "@/lib/utils";
import type { Citation } from "@/types/api";

interface CitationChipsProps {
  citations: Citation[];
  className?: string;
}

export function CitationChips({ citations, className }: CitationChipsProps) {
  if (citations.length === 0) return null;
  return (
    <ul className={cn("flex flex-wrap gap-1.5", className)}>
      {citations.map((citation) => (
        <li key={`${citation.document_id}-${citation.chunk_index}`}>
          <a
            href={documentFileUrl(citation.document_id, citation.page)}
            target="_blank"
            rel="noreferrer noopener"
            title={citation.snippet}
            className="inline-flex max-w-[260px] items-center gap-1.5 rounded-full border bg-muted/50 px-2 py-0.5 text-[11px] text-muted-foreground transition-colors hover:border-primary/50 hover:text-foreground"
          >
            <span className="flex size-4 shrink-0 items-center justify-center rounded-full bg-primary/10 text-[9px] font-semibold text-primary">
              {citation.index}
            </span>
            <FileText className="size-3 shrink-0" />
            <span className="truncate">{citation.filename}</span>
            <span className="shrink-0 text-muted-foreground/80">p.{citation.page}</span>
          </a>
        </li>
      ))}
    </ul>
  );
}
