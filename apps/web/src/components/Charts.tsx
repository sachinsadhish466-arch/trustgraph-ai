import React from "react";

export interface BarItem {
  label: string;
  value: number;
  colorClass?: string;
  suffix?: string;
}

export function HorizontalBarChart({ items, maxValue }: { items: BarItem[]; maxValue?: number }) {
  if (!items.length) {
    return <p className="text-sm text-slate-500 dark:text-slate-400">No metrics recorded yet.</p>;
  }
  const peak = maxValue ?? Math.max(...items.map((i) => i.value), 1);

  return (
    <div className="space-y-3">
      {items.map((item) => {
        const pct = Math.min(100, Math.max(0, (item.value / peak) * 100));
        return (
          <div key={item.label}>
            <div className="flex justify-between text-xs font-medium mb-1 text-slate-700 dark:text-slate-300">
              <span className="truncate pr-2">{item.label}</span>
              <span className="tabular-nums font-semibold">
                {item.value.toLocaleString()}
                {item.suffix || ""}
              </span>
            </div>
            <div className="h-2.5 w-full rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden">
              <div
                className={`h-full rounded-full transition-all duration-300 ${item.colorClass || "bg-navy-500"}`}
                style={{ width: `${pct}%` }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function CalibrationSvgChart({
  points,
}: {
  points: { mean_predicted: number; fraction_positive: number }[];
}) {
  if (!points.length) {
    return <p className="text-xs text-slate-500">Calibration bins unavailable.</p>;
  }
  const size = 220;
  const pad = 28;
  const plot = size - pad * 2;
  const toX = (v: number) => pad + v * plot;
  const toY = (v: number) => size - pad - v * plot;

  const polyline = points.map((p) => `${toX(p.mean_predicted)},${toY(p.fraction_positive)}`).join(" ");

  return (
    <svg viewBox={`0 0 ${size} ${size}`} className="w-full max-w-[260px] h-auto">
      <rect x={pad} y={pad} width={plot} height={plot} fill="none" stroke="currentColor" className="text-slate-200 dark:text-slate-700" />
      <line
        x1={pad}
        y1={size - pad}
        x2={size - pad}
        y2={pad}
        stroke="currentColor"
        strokeDasharray="4 4"
        className="text-slate-400"
      />
      <polyline fill="none" stroke="#2563eb" strokeWidth="2.5" points={polyline} />
      {points.map((p, idx) => (
        <circle
          key={idx}
          cx={toX(p.mean_predicted)}
          cy={toY(p.fraction_positive)}
          r={3.5}
          className="fill-blue-600 dark:fill-blue-400"
        />
      ))}
      <text x={size / 2} y={size - 6} textAnchor="middle" className="fill-slate-500 text-[10px]">
        Mean Predicted Prob
      </text>
    </svg>
  );
}
