import { useQueryClient } from "@tanstack/react-query";
import {
  createContext,
  useCallback,
  useContext,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";

import { getConversation } from "@/features/conversations/api";
import { conversationKeys } from "@/features/conversations/hooks";
import { ApiError, isApiError } from "@/lib/apiClient";
import type { Citation } from "@/types/api";

import { streamChat } from "./api";

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations: Citation[];
  error?: string | null;
}

export interface StreamingState {
  content: string;
  citations: Citation[];
  pending: boolean;
  error: string | null;
}

interface ChatContextValue {
  conversationId: string | null;
  messages: ChatMessage[];
  streaming: StreamingState | null;
  scope: string[] | null;
  error: string | null;
  setScope: (scope: string[] | null) => void;
  send: (question: string) => Promise<void>;
  stop: () => void;
  retry: () => void;
  newChat: () => void;
  loadConversation: (conversationId: string) => Promise<void>;
  dismissError: () => void;
}

const ChatContext = createContext<ChatContextValue | null>(null);

function localId(prefix: string): string {
  return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

export function ChatProvider({ children }: { children: ReactNode }) {
  const queryClient = useQueryClient();
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [streaming, setStreaming] = useState<StreamingState | null>(null);
  const [scope, setScope] = useState<string[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const runIdRef = useRef(0);
  const busyRef = useRef(false);
  const lastQuestionRef = useRef<string | null>(null);

  const stop = useCallback(() => {
    abortRef.current?.abort();
  }, []);

  const resetState = useCallback(() => {
    runIdRef.current += 1;
    busyRef.current = false;
    abortRef.current = null;
    lastQuestionRef.current = null;
    setConversationId(null);
    setMessages([]);
    setStreaming(null);
    setError(null);
  }, []);

  const newChat = useCallback(() => {
    abortRef.current?.abort();
    resetState();
  }, [resetState]);

  const loadConversation = useCallback(
    async (id: string) => {
      abortRef.current?.abort();
      runIdRef.current += 1;
      busyRef.current = false;
      setStreaming(null);
      setError(null);
      try {
        const detail = await getConversation(id);
        setConversationId(detail.id);
        setMessages(
          detail.messages.map((message) => ({
            id: message.id,
            role: message.role,
            content: message.content,
            citations: message.citations ?? [],
          })),
        );
      } catch (caught) {
        setError(
          isApiError(caught) ? caught.detail : "That conversation could not be loaded.",
        );
      }
    },
    [],
  );

  const send = useCallback(
    async (question: string) => {
      const trimmed = question.trim();
      if (!trimmed || busyRef.current) return;

      const runId = runIdRef.current + 1;
      runIdRef.current = runId;
      busyRef.current = true;
      lastQuestionRef.current = trimmed;

      const controller = new AbortController();
      abortRef.current = controller;
      setError(null);
      setMessages((current) => [
        ...current,
        { id: localId("user"), role: "user", content: trimmed, citations: [] },
      ]);
      setStreaming({ content: "", citations: [], pending: true, error: null });

      let answer = "";
      let citations: Citation[] = [];
      let assistantId: string | null = null;
      let activeConversation = conversationId;

      const isStale = () => runIdRef.current !== runId;

      try {
        for await (const event of streamChat(
          {
            question: trimmed,
            document_ids: scope,
            conversation_id: conversationId,
          },
          controller.signal,
        )) {
          if (isStale()) return;
          switch (event.type) {
            case "meta":
              assistantId = event.messageId;
              activeConversation = event.conversationId;
              setConversationId(event.conversationId);
              break;
            case "sources":
              citations = event.citations;
              setStreaming((state) => (state ? { ...state, citations } : state));
              break;
            case "token":
              answer += event.delta;
              setStreaming((state) =>
                state ? { ...state, content: answer, pending: false } : state,
              );
              break;
            case "done":
              break;
            case "error":
              throw new ApiError(0, event.code, event.message);
          }
        }

        if (isStale()) return;
        if (answer.trim()) {
          setMessages((current) => [
            ...current,
            {
              id: assistantId ?? localId("assistant"),
              role: "assistant",
              content: answer,
              citations,
            },
          ]);
        }
        setStreaming(null);
        void queryClient.invalidateQueries({ queryKey: conversationKeys.all });
        if (activeConversation) {
          void queryClient.invalidateQueries({
            queryKey: conversationKeys.detail(activeConversation),
          });
        }
      } catch (caught) {
        if (isStale()) return;
        if (caught instanceof DOMException && caught.name === "AbortError") {
          if (answer.trim()) {
            setMessages((current) => [
              ...current,
              {
                id: assistantId ?? localId("assistant"),
                role: "assistant",
                content: answer,
                citations,
              },
            ]);
          }
          setStreaming(null);
          return;
        }
        const message = isApiError(caught)
          ? caught.detail
          : "The answer stream failed. Try again.";
        setMessages((current) => [
          ...current,
          {
            id: assistantId ?? localId("assistant"),
            role: "assistant",
            content: answer,
            citations,
            error: message,
          },
        ]);
        setStreaming(null);
      } finally {
        if (runIdRef.current === runId) {
          busyRef.current = false;
          abortRef.current = null;
        }
      }
    },
    [conversationId, queryClient, scope],
  );

  const retry = useCallback(() => {
    const question = lastQuestionRef.current;
    if (!question || busyRef.current) return;
    setMessages((current) => {
      let lastUser = -1;
      current.forEach((message, index) => {
        if (message.role === "user") lastUser = index;
      });
      return lastUser === -1 ? current : current.slice(0, lastUser);
    });
    void send(question);
  }, [send]);

  const dismissError = useCallback(() => setError(null), []);

  const value = useMemo<ChatContextValue>(
    () => ({
      conversationId,
      messages,
      streaming,
      scope,
      error,
      setScope,
      send,
      stop,
      retry,
      newChat,
      loadConversation,
      dismissError,
    }),
    [
      conversationId,
      messages,
      streaming,
      scope,
      error,
      send,
      stop,
      retry,
      newChat,
      loadConversation,
      dismissError,
    ],
  );

  return <ChatContext.Provider value={value}>{children}</ChatContext.Provider>;
}

// eslint-disable-next-line react-refresh/only-export-components -- hook lives with its context
export function useChat(): ChatContextValue {
  const context = useContext(ChatContext);
  if (!context) throw new Error("useChat must be used inside <ChatProvider>");
  return context;
}
