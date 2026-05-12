"use client";

import { ChatShell } from "@/components/ChatShell";

export default function Home() {
  return (
    <main className="min-h-screen flex flex-col">
      <header className="border-b border-gray-200 bg-white px-6 py-4">
        <h1 className="text-xl font-semibold text-brand-800">
          BI Platform
        </h1>
        <p className="text-sm text-gray-500">
          Multi-Agent Business Intelligence
        </p>
      </header>
      <ChatShell />
    </main>
  );
}
