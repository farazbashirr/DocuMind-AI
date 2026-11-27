import { afterEach, describe, expect, it, vi } from "vitest";

import { streamChat, type ChatStreamEvent } from "@/features/chat/api";

function sseResponse(chunks: string[]): Response {
  const encoder = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(encoder.encode(chunk));
      controller.close();
    },
  });
  return new Response(body, {
    status: 200,
    headers: { "Content-Type": "text/event-stream" },
  });
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("streamChat", () => {
  it("yields typed events from the SSE stream", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        sseResponse([
          'event: meta\ndata: {"conversation_id":"c1","message_id":"m1"}\n\n',
          'event: sources\ndata: {"citations":[{"index":1,"document_id":"d1","filename":"a.pdf","page":2,"chunk_index":0,"score":0.8,"snippet":"x"}]}\n\n',
          'event: token\ndata: {"delta":"Hello "}\n\n',
          'event: token\ndata: {"delta":"world"}\n\n',
          'event: done\ndata: {"usage":{"prompt_tokens":1,"completion_tokens":2},"latency_ms":42,"model":"m"}\n\n',
        ]),
      ),
    );

    const events: ChatStreamEvent[] = [];
    for await (const event of streamChat({ question: "hi" })) events.push(event);

    expect(events[0]).toEqual({ type: "meta", conversationId: "c1", messageId: "m1" });
    expect(events[1]).toMatchObject({ type: "sources" });
    expect(events[2]).toEqual({ type: "token", delta: "Hello " });
    expect(events[4]).toEqual({
      type: "done",
      usage: { prompt_tokens: 1, completion_tokens: 2 },
      latencyMs: 42,
      model: "m",
    });
  });

  it("raises ApiError for pre-stream validation failures", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({
            type: "about:blank",
            title: "Conflict",
            status: 409,
            code: "document_not_ready",
            detail: "One or more documents are still processing.",
          }),
          { status: 409, headers: { "Content-Type": "application/problem+json" } },
        ),
      ),
    );

    const error = await (async () => {
      for await (const _event of streamChat({ question: "hi" })) {
        // no events expected
      }
    })().catch((caught: unknown) => caught);

    expect(error).toMatchObject({ status: 409, code: "document_not_ready" });
  });
});
