"use client";

import { useRef, useEffect } from "react";
import * as d3 from "d3";

interface HuffMapProps {
  data: Record<string, unknown> | undefined;
}

interface CandidateLocation {
  location: string;
  lat: number;
  lon: number;
  population: number;
  projected_new_share_pct: number;
  current_best_share_pct: number;
  avg_drive_time_min: number;
  demand_score: number;
}

export function HuffMap({ data }: HuffMapProps) {
  const svgRef = useRef<SVGSVGElement>(null);

  const candidates = (data?.results as CandidateLocation[]) || [];

  useEffect(() => {
    if (!svgRef.current || candidates.length === 0) return;

    const svg = d3.select(svgRef.current);
    svg.selectAll("*").remove();

    const width = 500;
    const height = 350;
    const margin = { top: 20, right: 20, bottom: 40, left: 40 };
    const innerWidth = width - margin.left - margin.right;
    const innerHeight = height - margin.top - margin.bottom;

    svg.attr("viewBox", `0 0 ${width} ${height}`);

    const g = svg
      .append("g")
      .attr("transform", `translate(${margin.left},${margin.top})`);

    // Scale based on lat/lon extent
    const lats = candidates.map((c) => c.lat);
    const lons = candidates.map((c) => c.lon);

    const xScale = d3
      .scaleLinear()
      .domain([Math.min(...lons) - 0.05, Math.max(...lons) + 0.05])
      .range([0, innerWidth]);

    const yScale = d3
      .scaleLinear()
      .domain([Math.min(...lats) - 0.02, Math.max(...lats) + 0.02])
      .range([innerHeight, 0]);

    const colorScale = d3
      .scaleSequential(d3.interpolateBlues)
      .domain([0, Math.max(...candidates.map((c) => c.projected_new_share_pct))]);

    const sizeScale = d3
      .scaleSqrt()
      .domain([0, Math.max(...candidates.map((c) => c.demand_score))])
      .range([8, 30]);

    // Draw candidate circles
    g.selectAll("circle")
      .data(candidates)
      .enter()
      .append("circle")
      .attr("cx", (d) => xScale(d.lon))
      .attr("cy", (d) => yScale(d.lat))
      .attr("r", (d) => sizeScale(d.demand_score))
      .attr("fill", (d) => colorScale(d.projected_new_share_pct))
      .attr("stroke", "#364fc7")
      .attr("stroke-width", 1.5)
      .attr("opacity", 0.8);

    // Labels
    g.selectAll("text.label")
      .data(candidates.slice(0, 3))
      .enter()
      .append("text")
      .attr("class", "label")
      .attr("x", (d) => xScale(d.lon))
      .attr("y", (d) => yScale(d.lat) - sizeScale(d.demand_score) - 4)
      .attr("text-anchor", "middle")
      .attr("font-size", "9px")
      .attr("font-weight", "600")
      .attr("fill", "#364fc7")
      .text((d, i) => `#${i + 1}: ${d.projected_new_share_pct.toFixed(1)}%`);

    // Axes
    g.append("g")
      .attr("transform", `translate(0,${innerHeight})`)
      .call(d3.axisBottom(xScale).ticks(5).tickFormat((d) => `${d.valueOf().toFixed(2)}W`))
      .selectAll("text")
      .attr("font-size", "8px");

    g.append("g")
      .call(d3.axisLeft(yScale).ticks(5).tickFormat((d) => `${d.valueOf().toFixed(2)}N`))
      .selectAll("text")
      .attr("font-size", "8px");

    // Title
    svg
      .append("text")
      .attr("x", width / 2)
      .attr("y", 14)
      .attr("text-anchor", "middle")
      .attr("font-size", "11px")
      .attr("font-weight", "600")
      .attr("fill", "#333")
      .text("Candidate Store Locations (size = demand score, color = market share)");
  }, [candidates]);

  if (candidates.length === 0) return null;

  return (
    <div className="mt-3 p-3 bg-white border border-gray-200 rounded-lg">
      <svg ref={svgRef} className="w-full" style={{ maxHeight: 350 }} />

      {/* Cannibalization chips */}
      <div className="mt-2 flex flex-wrap gap-1">
        {candidates.slice(0, 3).map((c, i) => (
          <div
            key={i}
            className="px-2 py-1 bg-blue-50 border border-blue-200 rounded text-xs text-blue-800"
          >
            #{i + 1} {c.location}: {c.projected_new_share_pct.toFixed(1)}% share,{" "}
            {c.avg_drive_time_min.toFixed(0)} min avg drive
          </div>
        ))}
      </div>
    </div>
  );
}
