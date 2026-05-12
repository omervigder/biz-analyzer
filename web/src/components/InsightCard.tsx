"use client";

import { useState } from "react";
import { InsightCard as InsightCardType } from "@/lib/sse";
import { XAITooltip } from "./XAITooltip";
import { ActionButtons } from "./ActionButtons";
import { ProgressiveDisclosure } from "./ProgressiveDisclosure";
import clsx from "clsx";

interface InsightCardProps {
  card: InsightCardType;
}

export function InsightCard({ card }: InsightCardProps) {
  const [showXAI, setShowXAI] = useState(false);
  const isError = card.card_type === "error";

  return (
    <div
      className={clsx(
        "border rounded-lg p-4 transition-shadow hover:shadow-md relative",
        {
          "border-red-200 bg-red-50": isError,
          "border-gray-200 bg-white": !isError,
        }
      )}
    >
      {/* Header */}
      <div className="flex items-start justify-between">
        <div className="flex-1">
          <h3
            className={clsx("font-semibold text-sm", {
              "text-red-800": isError,
              "text-gray-900": !isError,
            })}
          >
            {card.title}
          </h3>
          <p
            className={clsx("text-xs mt-1", {
              "text-red-600": isError,
              "text-gray-600": !isError,
            })}
          >
            {card.summary}
          </p>
        </div>

        {/* XAI info button */}
        {!isError && (
          <button
            onClick={() => setShowXAI(!showXAI)}
            className="ml-2 p-1 text-gray-400 hover:text-brand-600 transition-colors"
            title="Show explanation"
          >
            <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={2}
                d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"
              />
            </svg>
          </button>
        )}
      </div>

      {/* Confidence indicator */}
      {!isError && card.xai.confidence > 0 && (
        <div className="mt-2 flex items-center gap-2">
          <div className="flex-1 h-1.5 bg-gray-100 rounded-full overflow-hidden">
            <div
              className={clsx("h-full rounded-full transition-all", {
                "bg-green-500": card.xai.confidence >= 0.85,
                "bg-yellow-500": card.xai.confidence >= 0.7 && card.xai.confidence < 0.85,
                "bg-red-500": card.xai.confidence < 0.7,
              })}
              style={{ width: `${card.xai.confidence * 100}%` }}
            />
          </div>
          <span className="text-xs text-gray-500">
            {Math.round(card.xai.confidence * 100)}%
          </span>
        </div>
      )}

      {/* Low confidence warning */}
      {!isError && card.xai.confidence < 0.85 && card.xai.confidence > 0 && (
        <p className="text-xs text-yellow-700 bg-yellow-50 px-2 py-1 rounded mt-2">
          Low confidence — interpret results with caution
        </p>
      )}

      {/* XAI Tooltip */}
      {showXAI && <XAITooltip xai={card.xai} />}

      {/* Progressive disclosure for data */}
      {!isError && card.data && Object.keys(card.data).length > 0 && (
        <ProgressiveDisclosure data={card.data} />
      )}

      {/* Error-specific: list defined metrics */}
      {isError && card.data?.defined_metrics && (
        <div className="mt-3 p-2 bg-red-100 rounded text-xs text-red-700">
          <p className="font-medium mb-1">Available metrics:</p>
          <p>{(card.data.defined_metrics as string[]).join(", ")}</p>
        </div>
      )}

      {/* Action buttons (stub) */}
      {!isError && card.actions.length > 0 && (
        <ActionButtons actions={card.actions} />
      )}
    </div>
  );
}
