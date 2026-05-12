"use client";

import { useState, useCallback, useRef } from "react";

export interface StreamEvent {
  node: string;
  status: "start" | "complete" | "error";
  message: string;
  data: Record<string, unknown> | null;
}

export interface InsightCard {
  card_type: "market_basket" | "huff_gravity" | "error";
  title: string;
  summary: string;
  data: Record<string, unknown>;
  xai: {
    model: string;
    confidence: number;
    parameters: Record<string, unknown>;
    explanation: string;
    provenance: string[];
  };
  actions: Array<{ label: string; action_id: string }>;
}

export interface ChatResult {
  summary: string;
  insight_cards: InsightCard[];
  provenance: Record<string, unknown>;
  confidence: number;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  result?: ChatResult;
  events: StreamEvent[];
  isStreaming: boolean;
}

export function useSSEChat() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const esRef = useRef<EventSource | null>(null);

  const sendMessage = useCallback(async (message: string) => {
    const userMsg: ChatMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content: message,
      events: [],
      isStreaming: false,
    };

    const assistantMsg: ChatMessage = {
      id: crypto.randomUUID(),
      role: "assistant",
      content: "",
      events: [],
      isStreaming: true,
    };

    setMessages((prev) => [...prev, userMsg, assistantMsg]);
    setIsStreaming(true);

    try {
      // 1. POST to start session
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message }),
      });

      if (!res.ok) {
        throw new Error(`API error: ${res.status}`);
      }

      const { session_id } = await res.json();

      // 2. Connect to SSE stream
      const es = new EventSource(`/api/stream/${session_id}`);
      esRef.current = es;

      es.addEventListener("node_event", (e: MessageEvent) => {
        const event: StreamEvent = JSON.parse(e.data);
        setMessages((prev) =>
          prev.map((msg) =>
            msg.id === assistantMsg.id
              ? { ...msg, events: [...msg.events, event], content: event.message }
              : msg
          )
        );
      });

      es.addEventListener("result", (e: MessageEvent) => {
        const result: ChatResult = JSON.parse(e.data);
        setMessages((prev) =>
          prev.map((msg) =>
            msg.id === assistantMsg.id
              ? { ...msg, result, content: result.summary, isStreaming: false }
              : msg
          )
        );
      });

      es.addEventListener("error", (e: MessageEvent) => {
        let errorData;
        try {
          errorData = JSON.parse(e.data);
        } catch {
          errorData = { message: "Connection error" };
        }
        setMessages((prev) =>
          prev.map((msg) =>
            msg.id === assistantMsg.id
              ? { ...msg, content: errorData.message, isStreaming: false }
              : msg
          )
        );
        setIsStreaming(false);
        es.close();
      });

      es.addEventListener("done", () => {
        setIsStreaming(false);
        setMessages((prev) =>
          prev.map((msg) =>
            msg.id === assistantMsg.id ? { ...msg, isStreaming: false } : msg
          )
        );
        es.close();
      });

      es.onerror = () => {
        setIsStreaming(false);
        setMessages((prev) =>
          prev.map((msg) =>
            msg.id === assistantMsg.id ? { ...msg, isStreaming: false } : msg
          )
        );
        es.close();
      };
    } catch (error) {
      setIsStreaming(false);
      setMessages((prev) =>
        prev.map((msg) =>
          msg.id === assistantMsg.id
            ? {
                ...msg,
                content: `Error: ${error instanceof Error ? error.message : "Unknown error"}`,
                isStreaming: false,
              }
            : msg
        )
      );
    }
  }, []);

  return { messages, isStreaming, sendMessage };
}
