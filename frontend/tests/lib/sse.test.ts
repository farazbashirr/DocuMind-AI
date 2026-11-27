import { describe, expect, it } from "vitest";

import { parseSse, type SseEvent } from "@/lib/sse";

function streamFrom(chunks: Array<string | Uint8Array>): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder();
  return new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(typeof chunk === "string" ? encoder.encode(chunk) : chunk);
      }
      controller.close();
    },
  });
}

async function collect(chunks: Array<string | Uint8Array>): Promise<SseEvent[]> {
  const events: SseEvent[] = [];
  for await (const event of parseSse(streamFrom(chunks))) events.push(event);
  return events;
}

describe("parseSse", () => {
  it("parses named events with JSON payloads", async () => {
    const events = await collect([
      'event: meta\ndata: {"conversation_id":"c1"}\n\n',
      'event: token\ndata: {"delta":"Hello"}\n\n',
      "event: done\ndata: {}\n\n",
    ]);

    expect(events).toEqual([
      { event: "meta", data: { conversation_id: "c1" } },
      { event: "token", data: { delta: "Hello" } },
      { event: "done", data: {} },
    ]);
  });

  it("reassembles events split across network chunks", async () => {
    const events = await collect([
      "event: tok",
      'en\ndata: {"delta":"split',
      ' across"}\n',
      "\n",
    ]);

    expect(events).toEqual([{ event: "token", data: { delta: "split across" } }]);
  });

  it("handles CRLF boundaries and ignores comments", async () => {
    const events = await collect([
      ": connected\r\n\r\n",
      'event: token\r\ndata: {"delta":"a"}\r\n\r\n',
    ]);

    expect(events).toEqual([{ event: "token", data: { delta: "a" } }]);
  });

  it("preserves multi-byte characters split between chunks", async () => {
    const bytes = new TextEncoder().encode('data: {"delta":"héllo"}\n\n');
    // Split in the middle of the two-byte "é" sequence.
    const splitAt = bytes.indexOf(0xc3) + 1;
    const events = await collect([bytes.slice(0, splitAt), bytes.slice(splitAt)]);

    expect(events).toEqual([{ event: "message", data: { delta: "héllo" } }]);
  });

  it("falls back to raw text for non-JSON payloads", async () => {
    const events = await collect(["event: note\ndata: plain text\n\n"]);
    expect(events).toEqual([{ event: "note", data: "plain text" }]);
  });
});
