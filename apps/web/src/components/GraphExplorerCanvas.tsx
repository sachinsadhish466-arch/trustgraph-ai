"use client";

import React, { useMemo, useState } from "react";

export interface GraphNode {
  id: string;
  node_key: string;
  type: string;
  in_degree: number;
  out_degree: number;
  is_root: boolean;
}

export interface GraphEdge {
  source: string;
  target: string;
  relation: string;
  amount?: number | null;
  transaction_id?: string | null;
  timestamp?: string | null;
}

const TYPE_COLORS: Record<string, string> = {
  Account: "#2563eb",
  Device: "#f59e0b",
  IPAddress: "#8b5cf6",
  Merchant: "#10b981",
  Customer: "#0284c7",
  InsurancePolicy: "#0d9488",
  Claim: "#e11d48",
  Agent: "#ea580c",
  Provider: "#9333ea",
  PaymentAccount: "#dc2626",
  LoanApplication: "#4f46e5",
  Introducer: "#d97706",
};

export function GraphExplorerCanvas({
  nodes,
  edges,
  onSelectEntity,
}: {
  nodes: GraphNode[];
  edges: GraphEdge[];
  onSelectEntity?: (entityId: string) => void;
}) {
  const [selectedNode, setSelectedNode] = useState<GraphNode | null>(null);

  const positioned = useMemo(() => {
    const width = 760;
    const height = 460;
    const cx = width / 2;
    const cy = height / 2;

    const roots = nodes.filter((n) => n.is_root);
    const others = nodes.filter((n) => !n.is_root);

    const coords = new Map<string, { x: number; y: number }>();
    roots.forEach((n, idx) => {
      coords.set(n.id, { x: cx + idx * 24, y: cy });
    });

    others.forEach((n, idx) => {
      const ring = idx < 12 ? 1 : 2;
      const ringNodes = ring === 1 ? Math.min(others.length, 12) : Math.max(1, others.length - 12);
      const ringIdx = ring === 1 ? idx : idx - 12;
      const radius = ring === 1 ? 135 : 205;
      const angle = (2 * Math.PI * ringIdx) / ringNodes - Math.PI / 2;
      coords.set(n.id, {
        x: cx + Math.cos(angle) * (radius * 1.35),
        y: cy + Math.sin(angle) * radius,
      });
    });

    return { width, height, coords };
  }, [nodes]);

  if (!nodes.length) {
    return (
      <div className="rounded-lg border border-dashed border-slate-300 dark:border-slate-700 p-10 text-center text-sm text-slate-500">
        No entity graph nodes found for this identifier. Search an account, claim, or loan token above.
      </div>
    );
  }

  const nodeTypes = Array.from(new Set(nodes.map((n) => n.type)));

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap gap-3 text-xs">
        {nodeTypes.map((t) => (
          <span key={t} className="inline-flex items-center gap-1.5 text-slate-700 dark:text-slate-300">
            <span
              className="w-3 h-3 rounded-full inline-block"
              style={{ backgroundColor: TYPE_COLORS[t] || "#64748b" }}
            />
            {t}
          </span>
        ))}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-4 gap-4">
        <div className="lg:col-span-3 rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-navy-950 overflow-hidden">
          <svg viewBox={`0 0 ${positioned.width} ${positioned.height}`} className="w-full h-[440px]">
            <defs>
              <marker id="arrow" markerWidth="8" markerHeight="6" refX="16" refY="3" orient="auto">
                <polygon points="0 0, 8 3, 0 6" fill="#94a3b8" />
              </marker>
            </defs>
            {edges.map((e, i) => {
              const s = positioned.coords.get(e.source);
              const t = positioned.coords.get(e.target);
              if (!s || !t) return null;
              return (
                <g key={`${e.source}-${e.target}-${i}`}>
                  <line
                    x1={s.x}
                    y1={s.y}
                    x2={t.x}
                    y2={t.y}
                    stroke="#94a3b8"
                    strokeOpacity={0.55}
                    strokeWidth={1.5}
                    markerEnd="url(#arrow)"
                  />
                </g>
              );
            })}
            {nodes.map((n) => {
              const pt = positioned.coords.get(n.id);
              if (!pt) return null;
              const fill = TYPE_COLORS[n.type] || "#475569";
              const isSel = selectedNode?.id === n.id;
              return (
                <g
                  key={n.node_key}
                  className="cursor-pointer"
                  onClick={() => setSelectedNode(n)}
                  onDoubleClick={() => onSelectEntity?.(n.id)}
                >
                  <circle
                    cx={pt.x}
                    cy={pt.y}
                    r={n.is_root ? 18 : 12}
                    fill={fill}
                    stroke={isSel ? "#ffffff" : "#0f172a"}
                    strokeWidth={isSel ? 3 : 1.5}
                  />
                  <text
                    x={pt.x}
                    y={pt.y + (n.is_root ? 30 : 22)}
                    textAnchor="middle"
                    className="fill-slate-700 dark:fill-slate-200 text-[9px] font-medium"
                  >
                    {n.id}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>

        <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-4 space-y-3">
          <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">Node Inspector</h4>
          {selectedNode ? (
            <div className="space-y-2 text-sm">
              <div className="font-mono font-semibold text-slate-900 dark:text-white break-all">
                {selectedNode.id}
              </div>
              <div className="text-xs text-slate-600 dark:text-slate-300">Type: {selectedNode.type}</div>
              <div className="text-xs text-slate-600 dark:text-slate-300">
                In-Degree: {selectedNode.in_degree} | Out-Degree: {selectedNode.out_degree}
              </div>
              {onSelectEntity && (
                <button
                  onClick={() => onSelectEntity(selectedNode.id)}
                  className="mt-2 w-full rounded bg-navy-700 hover:bg-navy-500 text-white text-xs font-medium py-1.5 px-3"
                >
                  Re-center Graph on Node
                </button>
              )}
            </div>
          ) : (
            <p className="text-xs text-slate-500">Click any node in the graph to inspect degree and entity metadata. Double-click to re-center.</p>
          )}

          <div className="pt-3 border-t border-slate-200 dark:border-slate-800">
            <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">
              Recent Relationships ({edges.length})
            </h4>
            <div className="max-h-48 overflow-y-auto space-y-1.5 text-xs">
              {edges.slice(0, 15).map((e, idx) => (
                <div key={idx} className="p-1.5 rounded bg-slate-50 dark:bg-navy-950 font-mono text-[11px]">
                  {e.source} <span className="text-blue-600 dark:text-blue-400">[{e.relation}]</span> {e.target}
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
