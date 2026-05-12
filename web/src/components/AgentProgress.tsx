"use client";

import { StreamEvent } from "@/lib/sse";
import clsx from "clsx";

interface AgentProgressProps {
  events: StreamEvent[];
  isStreaming: boolean;
}

const NODE_ORDER = ["orchestrator", "data_engineer", "data_scientist", "narrator", "error_terminal"];
const NODE_LABELS: Record<string, string> = {
  orchestrator: "Planning",
  data_engineer: "Fetching Data",
  data_scientist: "Analyzing",
  narrator: "Composing",
  error_terminal: "Error",
};

export function AgentProgress({ events, isStreaming }: AgentProgressProps) {
  // Determine state of each node
  const nodeStates: Record<string, "pending" | "active" | "complete" | "error"> = {};

  for (const node of NODE_ORDER) {
    nodeStates[node] = "pending";
  }

  for (const event of events) {
    if (event.status === "start") {
      nodeStates[event.node] = "active";
    } else if (event.status === "complete") {
      nodeStates[event.node] = "complete";
    } else if (event.status === "error") {
      nodeStates[event.node] = "error";
    }
  }

  // Only show nodes that have been touched or are relevant
  const visibleNodes = NODE_ORDER.filter(
    (n) => nodeStates[n] !== "pending" || (n !== "error_terminal")
  );

  if (!isStreaming && events.length === 0) return null;

  return (
    <div className="flex items-center gap-1 py-2">
      {visibleNodes.map((node, idx) => {
        const state = nodeStates[node];
        if (state === "pending" && !isStreaming) return null;

        return (
          <div key={node} className="flex items-center">
            {idx > 0 && (
              <div
                className={clsx("w-4 h-px mx-1", {
                  "bg-brand-400": state === "complete",
                  "bg-gray-300": state === "pending",
                  "bg-brand-300": state === "active",
                  "bg-danger": state === "error",
                })}
              />
            )}
            <div
              className={clsx(
                "flex items-center gap-1 px-2 py-1 rounded-full text-xs font-medium",
                {
                  "bg-gray-100 text-gray-500": state === "pending",
                  "bg-brand-100 text-brand-700 animate-pulse": state === "active",
                  "bg-green-100 text-green-700": state === "complete",
                  "bg-red-100 text-red-700": state === "error",
                }
              )}
            >
              {state === "complete" && (
                <svg className="w-3 h-3" fill="currentColor" viewBox="0 0 20 20">
                  <path
                    fillRule="evenodd"
                    d="M16.707 5.293a1 1 0 010 1.414l-8 8a1 1 0 01-1.414 0l-4-4a1 1 0 011.414-1.414L8 12.586l7.293-7.293a1 1 0 011.414 0z"
                    clipRule="evenodd"
                  />
                </svg>
              )}
              {state === "active" && (
                <div className="w-2 h-2 bg-brand-500 rounded-full animate-ping" />
              )}
              {state === "error" && (
                <svg className="w-3 h-3" fill="currentColor" viewBox="0 0 20 20">
                  <path
                    fillRule="evenodd"
                    d="M4.293 4.293a1 1 0 011.414 0L10 8.586l4.293-4.293a1 1 0 111.414 1.414L11.414 10l4.293 4.293a1 1 0 01-1.414 1.414L10 11.414l-4.293 4.293a1 1 0 01-1.414-1.414L8.586 10 4.293 5.707a1 1 0 010-1.414z"
                    clipRule="evenodd"
                  />
                </svg>
              )}
              <span>{NODE_LABELS[node] || node}</span>
            </div>
          </div>
        );
      })}
    </div>
  );
}
