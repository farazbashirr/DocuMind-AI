import { AlertTriangle, RotateCcw, Sparkles } from "lucide-react";
import { useEffect, useRef } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

import { Button } from "@/components/ui/button";

import type { ChatMessage, StreamingState } from "../chat-provider";
import { CitationChips } from "./citation-chips";

interface MessageListProps {
  messages: ChatMessage[];
  streaming: StreamingState | null;
  onRetry: () => void;
}

function AssistantAvatar() {
  return (
    <span className="mt-0.5 flex size-7 shrink-0 items-center justify-center rounded-full bg-primary/10 text-primary">
      <Sparkles className="size-3.5" />
    </span>
  );
}

function Markdown({ content }: { content: string }) {
  return (
    <div className="prose-doc min-w-0 break-words">
      <ReactMarkdown remarkPlugins={[remarkGfm]}>{content}</ReactMarkdown>
    </div>
  );
}

function TypingDots() {
  return (
    <span className="flex items-center gap-1 py-1" aria-label="Assistant is thinking">
      {[0, 150, 300].map((delay) => (
        <span
          key={delay}
          className="size-1.5 animate-bounce rounded-full bg-muted-foreground/70"
          style={{ animationDelay: `${delay}ms` }}
        />
      ))}
    </span>
  );
}

export function MessageList({ messages, streaming, onRetry }: MessageListProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const stickToBottom = useRef(true);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    const onScroll = () => {
      const distance = container.scrollHeight - container.scrollTop - container.clientHeight;
      stickToBottom.current = distance < 120;
    };
    container.addEventListener("scroll", onScroll, { passive: true });
    return () => container.removeEventListener("scroll", onScroll);
  }, []);

  useEffect(() => {
    if (stickToBottom.current) {
      bottomRef.current?.scrollIntoView({ block: "end" });
    }
  }, [messages, streaming?.content]);

  return (
    <div ref={containerRef} className="scrollbar-thin flex-1 overflow-y-auto">
      <div className="mx-auto w-full max-w-3xl space-y-6 px-4 py-6">
        {messages.map((message) =>
          message.role === "user" ? (
            <div key={message.id} className="flex justify-end">
              <div className="max-w-[85%] rounded-2xl rounded-br-sm bg-primary px-4 py-2.5 text-sm text-primary-foreground shadow-sm">
                <p className="whitespace-pre-wrap break-words">{message.content}</p>
              </div>
            </div>
          ) : (
            <div key={message.id} className="flex gap-3">
              <AssistantAvatar />
              <div className="min-w-0 flex-1 space-y-2">
                {message.content ? (
                  <Markdown content={message.content} />
                ) : (
                  <p className="text-sm text-muted-foreground">No answer was produced.</p>
                )}
                <CitationChips citations={message.citations} />
                {message.error && (
                  <div className="flex flex-wrap items-center gap-2 rounded-lg border border-destructive/30 bg-destructive/5 px-3 py-2 text-xs text-destructive">
                    <AlertTriangle className="size-3.5 shrink-0" />
                    <span className="flex-1">{message.error}</span>
                    <Button variant="outline" size="sm" onClick={onRetry}>
                      <RotateCcw /> Try again
                    </Button>
                  </div>
                )}
              </div>
            </div>
          ),
        )}

        {streaming && (
          <div className="flex gap-3">
            <AssistantAvatar />
            <div className="min-w-0 flex-1 space-y-2">
              {streaming.content ? (
                <Markdown content={streaming.content} />
              ) : streaming.error ? null : (
                <TypingDots />
              )}
              <CitationChips citations={streaming.citations} />
              {streaming.error && (
                <div className="flex flex-wrap items-center gap-2 rounded-lg border border-destructive/30 bg-destructive/5 px-3 py-2 text-xs text-destructive">
                  <AlertTriangle className="size-3.5 shrink-0" />
                  <span className="flex-1">{streaming.error}</span>
                  <Button variant="outline" size="sm" onClick={onRetry}>
                    <RotateCcw /> Try again
                  </Button>
                </div>
              )}
            </div>
          </div>
        )}

        <div ref={bottomRef} />
      </div>
    </div>
  );
}
