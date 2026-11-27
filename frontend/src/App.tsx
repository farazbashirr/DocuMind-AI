import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { useState } from "react";
import { BrowserRouter, Route, Routes } from "react-router-dom";

import { AppShell } from "@/app/app-shell";
import { NotFound } from "@/app/not-found";
import { ChatProvider } from "@/features/chat/chat-provider";
import { ChatPage } from "@/features/chat/chat-page";
import { DocumentsPage } from "@/features/documents/documents-page";

export default function App() {
  const [queryClient] = useState(
    () =>
      new QueryClient({
        defaultOptions: {
          queries: {
            retry: 1,
            refetchOnWindowFocus: false,
            staleTime: 10_000,
          },
        },
      }),
  );

  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <ChatProvider>
          <Routes>
            <Route element={<AppShell />}>
              <Route index element={<ChatPage />} />
              <Route path="documents" element={<DocumentsPage />} />
              <Route path="*" element={<NotFound />} />
            </Route>
          </Routes>
        </ChatProvider>
      </BrowserRouter>
    </QueryClientProvider>
  );
}
