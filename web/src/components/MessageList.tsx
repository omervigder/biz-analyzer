"use client";

import { ChatMessage } from "@/lib/sse";
import { InsightCard } from "./InsightCard";
import { AgentProgress } from "./AgentProgress";
import { ChartPanel } from "./ChartPanel";
import { HuffMap } from "./HuffMap";

interface MessageListProps {
  messages: ChatMessage[];
}

export function MessageList({ messages }: MessageListProps) {
  return (
    <div className="flex-1 overflow-y-auto p-4 space-y-4">
      {messages.length === 0 && (
        <div className="text-center text-gray-400 mt-20">
          <p className="text-lg">Ask a question to get started</p>
          <p className="text-sm mt-2">
            Try asking about product associations or optimal store locations
          </p>
        </div>
      )}

      {messages.map((msg) => (
        <div
          key={msg.id}
          className={`flex ${msg.role === "user" ? "justify-end" : "justify-start"}`}
        >
          <div
            className={`max-w-[85%] ${
              msg.role === "user"
                ? "bg-brand-600 text-white rounded-2xl rounded-br-sm px-4 py-3"
                : "bg-white border border-gray-200 rounded-2xl rounded-bl-sm px-4 py-3 shadow-sm"
            }`}
          >
            {msg.role === "user" ? (
              <p className="text-sm">{msg.content}</p>
            ) : (
              <AssistantMessage message={msg} />
            )}
          </div>
        </div>
      ))}
    </div>
  );
}

function AssistantMessage({ message }: { message: ChatMessage }) {
  const { events, result, isStreaming, content } = message;

  return (
    <div className="space-y-3">
      {/* Agent progress indicator */}
      {(isStreaming || events.length > 0) && (
        <AgentProgress events={events} isStreaming={isStreaming} />
      )}

      {/* Narrative summary */}
      {result?.summary && (
        <p className="text-sm text-gray-800">{result.summary}</p>
      )}

      {/* Show streaming message if no result yet */}
      {!result && content && (
        <p className="text-sm text-gray-600 italic">{content}</p>
      )}

      {/* Insight cards */}
      {result?.insight_cards && result.insight_cards.length > 0 && (
        <div className="space-y-3 mt-3">
          {result.insight_cards.map((card, i) => (
            <InsightCard key={i} card={card} />
          ))}
        </div>
      )}

      {/* Chart visualization */}
      {result?.insight_cards?.some((c) => c.card_type === "market_basket") && (
        <ChartPanel
          data={result.insight_cards.find((c) => c.card_type === "market_basket")?.data}
          type="market_basket"
        />
      )}

      {result?.insight_cards?.some((c) => c.card_type === "huff_gravity") && (
        <HuffMap
          data={result.insight_cards.find((c) => c.card_type === "huff_gravity")?.data}
        />
      )}
    </div>
  );
}
