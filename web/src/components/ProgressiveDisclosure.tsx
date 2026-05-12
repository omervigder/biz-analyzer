"use client";

import { useState } from "react";
import clsx from "clsx";

interface ProgressiveDisclosureProps {
  data: Record<string, unknown>;
}

export function ProgressiveDisclosure({ data }: ProgressiveDisclosureProps) {
  const [level, setLevel] = useState(0); // 0=collapsed, 1=summary, 2=full

  const results = (data.results as Array<Record<string, unknown>>) || [];
  if (results.length === 0) return null;

  return (
    <div className="mt-3">
      <button
        onClick={() => setLevel((l) => (l + 1) % 3)}
        className="text-xs text-brand-600 hover:text-brand-800 font-medium transition-colors"
      >
        {level === 0 && "Show details"}
        {level === 1 && "Show raw data"}
        {level === 2 && "Collapse"}
      </button>

      {/* Level 1: Summary KPIs */}
      {level >= 1 && (
        <div className="mt-2 grid grid-cols-3 gap-2">
          {results.slice(0, 3).map((result, i) => (
            <div key={i} className="p-2 bg-gray-50 rounded text-center">
              <p className="text-xs text-gray-500">
                {result.antecedents
                  ? (result.antecedents as string[]).join(", ")
                  : result.location
                  ? String(result.location)
                  : `Item ${i + 1}`}
              </p>
              <p className="text-sm font-semibold text-gray-800">
                {result.lift
                  ? `${result.lift}x`
                  : result.projected_new_share_pct
                  ? `${result.projected_new_share_pct}%`
                  : "-"}
              </p>
            </div>
          ))}
        </div>
      )}

      {/* Level 2: Full data table */}
      {level >= 2 && results.length > 0 && (
        <div className="mt-2 overflow-x-auto">
          <table className="w-full text-xs border-collapse">
            <thead>
              <tr className="border-b border-gray-200">
                {Object.keys(results[0]).map((key) => (
                  <th
                    key={key}
                    className="text-left py-1 px-2 text-gray-500 font-medium"
                  >
                    {key}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {results.slice(0, 10).map((row, i) => (
                <tr
                  key={i}
                  className={clsx("border-b border-gray-100", {
                    "bg-gray-50": i % 2 === 0,
                  })}
                >
                  {Object.values(row).map((val, j) => (
                    <td key={j} className="py-1 px-2 text-gray-700">
                      {Array.isArray(val) ? val.join(", ") : String(val ?? "")}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          {results.length > 10 && (
            <p className="text-xs text-gray-400 mt-1">
              Showing 10 of {results.length} results
            </p>
          )}
        </div>
      )}
    </div>
  );
}
