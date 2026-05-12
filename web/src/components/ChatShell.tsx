"use client";

import { useSSEChat } from "@/lib/sse";
import { MessageList } from "./MessageList";
import { ChatInput } from "./ChatInput";
import { Toaster } from "react-hot-toast";

export function ChatShell() {
  const { messages, isStreaming, sendMessage } = useSSEChat();

  return (
    <div className="flex-1 flex flex-col max-w-5xl mx-auto w-full">
      <Toaster position="top-right" />
      <MessageList messages={messages} />
      <ChatInput onSubmit={sendMessage} disabled={isStreaming} />
    </div>
  );
}
