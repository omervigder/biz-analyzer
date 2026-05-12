"use client";

import { useState, FormEvent } from "react";

interface ChatInputProps {
  onSubmit: (message: string) => void;
  disabled: boolean;
}

export function ChatInput({ onSubmit, disabled }: ChatInputProps) {
  const [input, setInput] = useState("");

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || disabled) return;
    onSubmit(trimmed);
    setInput("");
  };

  return (
    <form
      onSubmit={handleSubmit}
      className="sticky bottom-0 bg-white border-t border-gray-200 p-4"
    >
      <div className="flex gap-3">
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          disabled={disabled}
          placeholder={
            disabled
              ? "Waiting for response..."
              : "Ask about product associations or store locations..."
          }
          className="flex-1 px-4 py-3 border border-gray-300 rounded-lg
                     focus:outline-none focus:ring-2 focus:ring-brand-500 focus:border-transparent
                     disabled:bg-gray-100 disabled:cursor-not-allowed
                     text-sm"
        />
        <button
          type="submit"
          disabled={disabled || !input.trim()}
          className="px-6 py-3 bg-brand-600 text-white rounded-lg font-medium
                     hover:bg-brand-700 disabled:bg-gray-300 disabled:cursor-not-allowed
                     transition-colors text-sm"
        >
          Send
        </button>
      </div>
      <div className="mt-2 flex gap-2">
        <SuggestionChip
          text="What goes well with bread?"
          onClick={() => !disabled && onSubmit("What goes well with bread?")}
        />
        <SuggestionChip
          text="Where should we open store #21?"
          onClick={() => !disabled && onSubmit("Where should we open store #21?")}
        />
        <SuggestionChip
          text="Show me churn rate"
          onClick={() => !disabled && onSubmit("Show me churn rate")}
        />
      </div>
    </form>
  );
}

function SuggestionChip({ text, onClick }: { text: string; onClick: () => void }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className="px-3 py-1 text-xs border border-gray-200 rounded-full
                 text-gray-600 hover:bg-gray-100 hover:border-gray-300
                 transition-colors"
    >
      {text}
    </button>
  );
}
