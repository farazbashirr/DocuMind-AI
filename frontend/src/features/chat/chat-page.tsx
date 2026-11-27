import { FileText, Sparkles } from "lucide-react";
import { useEffect } from "react";
import { Link, useSearchParams } from "react-router-dom";

import { Button } from "@/components/ui/button";

import { useDocuments } from "@/features/documents/hooks";

import { useChat } from "./chat-provider";
import { Composer } from "./components/composer";
import { MessageList } from "./components/message-list";

const SUGGESTIONS = [
  "Summarize the key points of these documents.",
  "What are the main risks or open questions?",
  "List the most important dates, figures, and names.",
];

function EmptyState({ onAsk }: { onAsk: (question: string) => void }) {
  return (
    <div className="flex flex-1 items-center justify-center px-4 py-10">
      <div className="w-full max-w-2xl space-y-6 text-center">
        <span className="mx-auto flex size-12 items-center justify-center rounded-2xl bg-primary/10 text-primary">
          <Sparkles className="size-6" />
        </span>
        <div className="space-y-1.5">
          <h1 className="text-2xl font-semibold tracking-tight">Ask your documents</h1>
          <p className="text-sm text-muted-foreground">
            Get grounded answers with page-level citations from the PDFs you have indexed.
          </p>
        </div>
        <div className="grid gap-2 sm:grid-cols-3">
          {SUGGESTIONS.map((suggestion) => (
            <button
              key={suggestion}
              type="button"
              onClick={() => onAsk(suggestion)}
              className="rounded-lg border bg-card px-3 py-3 text-left text-xs leading-relaxed text-muted-foreground transition-colors hover:border-primary/50 hover:bg-accent/40 hover:text-foreground"
            >
              {suggestion}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}

export function ChatPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const {
    conversationId,
    messages,
    streaming,
    scope,
    setScope,
    error,
    send,
    stop,
    retry,
    newChat,
    loadConversation,
    dismissError,
  } = useChat();

  const readyDocs = useDocuments({ status: "ready", limit: 1 });
  const hasDocuments = (readyDocs.data?.total ?? 0) > 0;

  // Load a conversation when the URL points at one.
  useEffect(() => {
    const target = searchParams.get("c");
    if (target && target !== conversationId) {
      void loadConversation(target);
    }
  }, [searchParams, conversationId, loadConversation]);

  // Keep the URL shareable once a new conversation has an id.
  useEffect(() => {
    if (conversationId && searchParams.get("c") !== conversationId) {
      setSearchParams({ c: conversationId }, { replace: true });
    }
  }, [conversationId, searchParams, setSearchParams]);

  const startNewChat = () => {
    newChat();
    if (searchParams.get("c")) setSearchParams({}, { replace: true });
  };

  return (
    <div className="flex h-full min-h-0 flex-col">
      {error && (
        <div className="border-b border-destructive/30 bg-destructive/5 px-4 py-2 text-xs text-destructive">
          <div className="mx-auto flex max-w-3xl items-center justify-between gap-3">
            <span>{error}</span>
            <Button variant="ghost" size="sm" onClick={dismissError}>
              Dismiss
            </Button>
          </div>
        </div>
      )}

      {!hasDocuments && !readyDocs.isLoading && (
        <div className="border-b bg-muted/40 px-4 py-2 text-xs text-muted-foreground">
          <div className="mx-auto flex max-w-3xl items-center justify-between gap-3">
            <span className="flex items-center gap-1.5">
              <FileText className="size-3.5" />
              No indexed documents yet. Upload a PDF to get cited answers.
            </span>
            <Button variant="outline" size="sm" asChild>
              <Link to="/documents">Add documents</Link>
            </Button>
          </div>
        </div>
      )}

      {messages.length === 0 && !streaming ? (
        <EmptyState onAsk={(question) => void send(question)} />
      ) : (
        <MessageList messages={messages} streaming={streaming} onRetry={retry} />
      )}

      <Composer
        onSend={(question) => void send(question)}
        onStop={stop}
        streaming={streaming !== null}
        scope={scope}
        onScopeChange={setScope}
      />

      {messages.length > 0 && (
        <div className="flex justify-center pb-1">
          <Button variant="link" size="sm" onClick={startNewChat} className="text-[11px]">
            Start a new conversation
          </Button>
        </div>
      )}
    </div>
  );
}
