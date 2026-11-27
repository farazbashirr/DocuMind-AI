import { Check, ChevronDown, Files } from "lucide-react";
import { useState } from "react";

import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { cn } from "@/lib/utils";

import { useDocuments } from "@/features/documents/hooks";

interface ScopeSelectorProps {
  scope: string[] | null;
  onChange: (scope: string[] | null) => void;
  disabled?: boolean;
}

export function ScopeSelector({ scope, onChange, disabled }: ScopeSelectorProps) {
  const [open, setOpen] = useState(false);
  const { data, isLoading } = useDocuments({ status: "ready", limit: 100 });

  const documents = data?.items ?? [];
  const selected = scope ?? [];
  const allSelected = scope === null;

  const label = allSelected
    ? "All documents"
    : selected.length === 0
      ? "All documents"
      : selected.length === 1
        ? (documents.find((item) => item.id === selected[0])?.filename ?? "1 document")
        : `${selected.length} documents`;

  const toggle = (id: string) => {
    if (allSelected) {
      onChange([id]);
      return;
    }
    const next = selected.includes(id)
      ? selected.filter((item) => item !== id)
      : [...selected, id];
    onChange(next.length === 0 ? null : next);
  };

  return (
    <div className="relative">
      <Button
        type="button"
        variant="outline"
        size="sm"
        disabled={disabled}
        onClick={() => setOpen((value) => !value)}
        aria-expanded={open}
        aria-haspopup="listbox"
        className="max-w-[240px] justify-between"
      >
        <span className="flex min-w-0 items-center gap-1.5">
          <Files className="size-3.5 shrink-0" />
          <span className="truncate">{label}</span>
        </span>
        <ChevronDown className={cn("transition-transform", open && "rotate-180")} />
      </Button>

      {open && (
        <>
          <button
            type="button"
            aria-label="Close document selector"
            className="fixed inset-0 z-40 cursor-default"
            onClick={() => setOpen(false)}
          />
          <div
            role="listbox"
            aria-multiselectable="true"
            className="absolute bottom-full left-0 z-50 mb-2 max-h-72 w-72 overflow-y-auto rounded-lg border bg-card p-1 shadow-xl"
          >
            <button
              type="button"
              role="option"
              aria-selected={allSelected}
              onClick={() => {
                onChange(null);
                setOpen(false);
              }}
              className="flex w-full items-center justify-between rounded-md px-2 py-1.5 text-left text-xs hover:bg-accent"
            >
              <span className="font-medium">All documents</span>
              {allSelected && <Check className="size-3.5 text-primary" />}
            </button>
            <div className="my-1 h-px bg-border" />
            {isLoading ? (
              <div className="space-y-1 p-1">
                <Skeleton className="h-6 w-full" />
                <Skeleton className="h-6 w-full" />
              </div>
            ) : documents.length === 0 ? (
              <p className="px-2 py-3 text-xs text-muted-foreground">
                No indexed documents yet.
              </p>
            ) : (
              documents.map((document) => {
                const checked = !allSelected && selected.includes(document.id);
                return (
                  <button
                    key={document.id}
                    type="button"
                    role="option"
                    aria-selected={checked}
                    onClick={() => toggle(document.id)}
                    className="flex w-full items-center justify-between gap-2 rounded-md px-2 py-1.5 text-left text-xs hover:bg-accent"
                  >
                    <span className="truncate">{document.filename}</span>
                    {checked && <Check className="size-3.5 shrink-0 text-primary" />}
                  </button>
                );
              })
            )}
          </div>
        </>
      )}
    </div>
  );
}
