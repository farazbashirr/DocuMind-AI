import { MessageSquare, Trash2 } from "lucide-react";
import { useNavigate } from "react-router-dom";

import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { cn, formatDate } from "@/lib/utils";

import { useChat } from "@/features/chat/chat-provider";

import { useConversations, useDeleteConversation } from "../hooks";

export function ConversationList({ onNavigate }: { onNavigate?: () => void }) {
  const navigate = useNavigate();
  const { data, isLoading, isError } = useConversations();
  const { conversationId, loadConversation, newChat } = useChat();
  const deleteMutation = useDeleteConversation();

  const open = (id: string) => {
    void loadConversation(id);
    navigate(`/?c=${encodeURIComponent(id)}`);
    onNavigate?.();
  };

  if (isLoading) {
    return (
      <div className="space-y-1.5 px-1">
        {Array.from({ length: 5 }).map((_, index) => (
          <Skeleton key={index} className="h-8 w-full" />
        ))}
      </div>
    );
  }

  if (isError) {
    return <p className="px-2 py-2 text-xs text-muted-foreground">History unavailable.</p>;
  }

  if (!data || data.items.length === 0) {
    return (
      <p className="px-2 py-2 text-xs text-muted-foreground">
        Your conversations will appear here.
      </p>
    );
  }

  return (
    <ul className="space-y-0.5">
      {data.items.map((conversation) => {
        const active = conversation.id === conversationId;
        return (
          <li key={conversation.id} className="group relative">
            <button
              type="button"
              onClick={() => open(conversation.id)}
              className={cn(
                "flex w-full items-center gap-2 rounded-md py-1.5 pl-2 pr-8 text-left text-xs transition-colors",
                active
                  ? "bg-accent font-medium text-foreground"
                  : "text-sidebar-foreground hover:bg-accent/70",
              )}
            >
              <MessageSquare className="size-3.5 shrink-0 text-muted-foreground" />
              <span className="min-w-0 flex-1">
                <span className="block truncate">{conversation.title || "Untitled"}</span>
                <span className="block text-[10px] font-normal text-muted-foreground">
                  {conversation.message_count} messages · {formatDate(conversation.updated_at)}
                </span>
              </span>
            </button>
            <Button
              variant="ghost"
              size="icon"
              aria-label={`Delete ${conversation.title}`}
              disabled={deleteMutation.isPending}
              onClick={() => {
                deleteMutation.mutate(conversation.id, {
                  onSuccess: () => {
                    if (active) {
                      newChat();
                      navigate("/");
                    }
                  },
                });
              }}
              className="absolute right-1 top-1/2 size-6 -translate-y-1/2 text-muted-foreground opacity-0 transition-opacity hover:text-destructive group-hover:opacity-100 focus-visible:opacity-100"
            >
              <Trash2 className="size-3.5" />
            </Button>
          </li>
        );
      })}
    </ul>
  );
}
