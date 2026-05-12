"use client";

interface XAITooltipProps {
  xai: {
    model: string;
    confidence: number;
    parameters: Record<string, unknown>;
    explanation: string;
    provenance: string[];
  };
}

export function XAITooltip({ xai }: XAITooltipProps) {
  return (
    <div className="mt-3 p-3 bg-gray-50 border border-gray-200 rounded-lg text-xs space-y-2">
      <h4 className="font-semibold text-gray-700 uppercase tracking-wide text-[10px]">
        Explainability
      </h4>

      <div className="grid grid-cols-2 gap-2">
        <div>
          <span className="text-gray-500">Model:</span>
          <p className="font-medium text-gray-800">{xai.model}</p>
        </div>
        <div>
          <span className="text-gray-500">Confidence:</span>
          <p className="font-medium text-gray-800">
            {Math.round(xai.confidence * 100)}%
          </p>
        </div>
      </div>

      {Object.keys(xai.parameters).length > 0 && (
        <div>
          <span className="text-gray-500">Parameters:</span>
          <p className="font-mono text-gray-700 mt-0.5">
            {Object.entries(xai.parameters)
              .map(([k, v]) => `${k}=${v}`)
              .join(", ")}
          </p>
        </div>
      )}

      <div>
        <span className="text-gray-500">Explanation:</span>
        <p className="text-gray-700 mt-0.5">{xai.explanation}</p>
      </div>

      {xai.provenance.length > 0 && (
        <div>
          <span className="text-gray-500">Data Sources:</span>
          <ul className="mt-0.5 list-disc list-inside text-gray-700">
            {xai.provenance.map((source, i) => (
              <li key={i}>{source}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
