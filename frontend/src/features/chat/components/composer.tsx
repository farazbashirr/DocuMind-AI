import { ArrowUp, Square } from "lucide-react";
import { useEffect, useRef, useState, type KeyboardEvent } from "react";

import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

import { ScopeSelector } from "./scope-selector";

interface ComposerProps {
  onSend: (question: string) => void;
  onStop: () => void;
  streaming: boolean;
  scope: string[] | null;
  onScopeChange: (scope: string[] | null) => void;
  maxLength?: number;
}

export function Composer({
  onSend,
  onStop,
  streaming,
  scope,
  onScopeChange,
  maxLength = 2000,
}: ComposerProps) {
  const [value, setValue] = useState("");
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const textarea = textareaRef.current;
    if (!textarea) return;
    textarea.style.height = "auto";
    textarea.style.height = `${Math.min(textarea.scrollHeight, 200)}px`;
  }, [value]);

  const submit = () => {
    const question = value.trim();
    if (!question || streaming) return;
    onSend(question);
    setValue("");
  };

  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      submit();
    }
  };

  return (
    <div className="border-t bg-background/80 backdrop-blur">
      <div className="mx-auto w-full max-w-3xl px-4 py-3">
        <div className="rounded-xl border bg-card p-2 shadow-sm focus-within:ring-2 focus-within:ring-ring">
          <textarea
            ref={textareaRef}
            value={value}
            onChange={(event) => setValue(event.target.value.slice(0, maxLength))}
            onKeyDown={onKeyDown}
            rows={1}
            placeholder="Ask a question about your documents…"
            aria-label="Question"
            className="max-h-[200px] w-full resize-none bg-transparent px-2 py-1.5 text-sm outline-none placeholder:text-muted-foreground"
          />
          <div className="flex items-center justify-between gap-2 pt-1">
            <ScopeSelector scope={scope} onChange={onScopeChange} disabled={streaming} />
            <div className="flex items-center gap-2">
              <span
                className={cn(
                  "text-[11px] text-muted-foreground",
                  value.length > maxLength - 100 && "text-destructive",
                )}
              >
                {value.length}/{maxLength}
              </span>
              {streaming ? (
                <Button size="sm" variant="secondary" onClick={onStop} aria-label="Stop generating">
                  <Square className="fill-current" /> Stop
                </Button>
              ) : (
                <Button
                  size="icon"
                  onClick={submit}
                  disabled={!value.trim()}
                  aria-label="Send question"
                  className="rounded-lg"
                >
                  <ArrowUp />
                </Button>
              )}
            </div>
          </div>
        </div>
        <p className="mt-1.5 text-center text-[11px] text-muted-foreground">
          Answers are generated from your documents. Verify important details with the cited
          pages.
        </p>
      </div>
    </div>
  );
}
