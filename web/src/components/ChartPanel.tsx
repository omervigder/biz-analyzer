"use client";

import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Cell,
} from "recharts";

interface ChartPanelProps {
  data: Record<string, unknown> | undefined;
  type: "market_basket" | "huff_gravity";
}

const COLORS = ["#4c6ef5", "#748ffc", "#91a7ff", "#bac8ff", "#dbe4ff"];

export function ChartPanel({ data, type }: ChartPanelProps) {
  if (!data) return null;

  const results = (data.results as Array<Record<string, unknown>>) || [];
  if (results.length === 0) return null;

  if (type === "market_basket") {
    return <BasketChart results={results} />;
  }

  return null;
}

function BasketChart({ results }: { results: Array<Record<string, unknown>> }) {
  // Format data for Recharts bar chart
  const chartData = results.slice(0, 8).map((rule) => ({
    name: `${(rule.antecedents as string[])?.join(", ") || "?"} → ${
      (rule.consequents as string[])?.join(", ") || "?"
    }`,
    lift: Number(rule.lift) || 0,
    confidence: Number(rule.confidence) || 0,
    support: Number(rule.support) || 0,
  }));

  return (
    <div className="mt-3 p-3 bg-white border border-gray-200 rounded-lg">
      <h4 className="text-xs font-semibold text-gray-600 mb-2 uppercase tracking-wide">
        Association Rules by Lift
      </h4>
      <ResponsiveContainer width="100%" height={220}>
        <BarChart
          data={chartData}
          layout="vertical"
          margin={{ top: 5, right: 30, left: 120, bottom: 5 }}
        >
          <CartesianGrid strokeDasharray="3 3" stroke="#f1f3f5" />
          <XAxis type="number" tick={{ fontSize: 10 }} />
          <YAxis
            type="category"
            dataKey="name"
            tick={{ fontSize: 9 }}
            width={115}
          />
          <Tooltip
            contentStyle={{ fontSize: 11 }}
            formatter={(value: number, name: string) => [
              name === "lift" ? `${value.toFixed(2)}x` : `${(value * 100).toFixed(1)}%`,
              name.charAt(0).toUpperCase() + name.slice(1),
            ]}
          />
          <Bar dataKey="lift" name="Lift" radius={[0, 4, 4, 0]}>
            {chartData.map((_, idx) => (
              <Cell key={idx} fill={COLORS[idx % COLORS.length]} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
