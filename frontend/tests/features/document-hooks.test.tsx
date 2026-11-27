import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, renderHook, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { documentKeys, useDeleteDocument } from "@/features/documents/hooks";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("useDeleteDocument", () => {
  it("invalidates document queries after an empty 202 deletion", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(null, { status: 202 }));
    vi.stubGlobal("fetch", fetchMock);

    const queryClient = new QueryClient();
    const invalidate = vi.spyOn(queryClient, "invalidateQueries");
    const wrapper = ({ children }: { children: ReactNode }) => (
      <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
    );

    const { result } = renderHook(() => useDeleteDocument(), { wrapper });
    await act(async () => {
      await result.current.mutateAsync("doc-1");
    });

    await waitFor(() => {
      expect(invalidate).toHaveBeenCalledWith({ queryKey: documentKeys.all });
    });
    expect(fetchMock).toHaveBeenCalledWith(
      expect.stringContaining("/documents/doc-1"),
      expect.objectContaining({ method: "DELETE" }),
    );
  });
});
