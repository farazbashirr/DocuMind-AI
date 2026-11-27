import { afterEach, describe, expect, it, vi } from "vitest";

import { ApiError, apiFetch, documentFileUrl } from "@/lib/apiClient";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("apiFetch", () => {
  it("returns parsed JSON on success", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(jsonResponse({ status: "ok" })),
    );

    await expect(apiFetch<{ status: string }>("/health")).resolves.toEqual({ status: "ok" });
  });

  it("sends JSON bodies with the right content type", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ ok: true }));
    vi.stubGlobal("fetch", fetchMock);

    await apiFetch("/chat", { method: "POST", body: JSON.stringify({ question: "hi" }) });

    const [, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(new Headers(init.headers).get("Content-Type")).toBe("application/json");
  });

  it("maps problem+json errors to ApiError", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        jsonResponse(
          {
            type: "about:blank",
            title: "Not found",
            status: 404,
            code: "document_not_found",
            detail: "Document not found.",
          },
          404,
        ),
      ),
    );

    await expect(apiFetch("/documents/x")).rejects.toMatchObject({
      name: "ApiError",
      status: 404,
      code: "document_not_found",
      detail: "Document not found.",
    });
  });

  it("returns undefined for 204 responses", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(null, { status: 204 })));
    await expect(apiFetch("/documents/x", { method: "DELETE" })).resolves.toBeUndefined();
  });

  it("returns undefined for empty 202 responses", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(null, { status: 202 })));
    await expect(apiFetch("/documents/x", { method: "DELETE" })).resolves.toBeUndefined();
  });

  it("parses JSON success bodies for non-204 statuses", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(jsonResponse({ id: "doc-1", status: "deleting" }, 202)),
    );
    await expect(apiFetch<{ id: string; status: string }>("/documents/doc-1")).resolves.toEqual({
      id: "doc-1",
      status: "deleting",
    });
  });

  it("rejects non-2xx responses with empty bodies", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(null, { status: 500 })));
    await expect(apiFetch("/documents/x")).rejects.toMatchObject({
      name: "ApiError",
      status: 500,
      code: "request_failed",
    });
  });

  it("wraps network failures", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("failed to fetch")));

    const error = await apiFetch("/health").catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).code).toBe("network_error");
  });
});

describe("documentFileUrl", () => {
  it("adds a page fragment when requested", () => {
    expect(documentFileUrl("abc")).toBe("/api/v1/documents/abc/file");
    expect(documentFileUrl("abc", 3)).toBe("/api/v1/documents/abc/file#page=3");
  });
});
