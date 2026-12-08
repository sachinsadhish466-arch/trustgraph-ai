"use client";

import React, { useEffect, useState } from "react";
import { apiFetch } from "@/lib/api";
import { GraphExplorerCanvas } from "@/components/GraphExplorerCanvas";

export default function GraphExplorerPage() {
  const [entityId, setEntityId] = useState("acct_0485");
  const [depth, setDepth] = useState(2);
  const [network, setNetwork] = useState<any | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadGraph = async (target: string, d: number) => {
    setError(null);
    try {
      const res = await apiFetch(`/accounts/${encodeURIComponent(target)}/network?depth=${d}&limit=80`);
      setNetwork(res);
    } catch (err: any) {
      setError(err.message);
    }
  };

  useEffect(() => {
    loadGraph(entityId, depth);
  }, []);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold">Account & Entity Graph Explorer</h1>
        <p className="text-sm text-slate-500 dark:text-slate-400">
          Traverse connected accounts, shared devices, IP clusters, claims, providers, and loan introducers.
        </p>
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          loadGraph(entityId, depth);
        }}
        className="flex flex-wrap gap-3 items-center"
      >
        <input
          value={entityId}
          onChange={(e) => setEntityId(e.target.value)}
          placeholder="Entity ID (e.g. acct_0485, prov_0110, pay_ring_01)..."
          className="flex-1 min-w-[240px] max-w-md rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-900 px-3 py-2 text-xs font-mono"
        />
        <select
          value={depth}
          onChange={(e) => setDepth(Number(e.target.value))}
          className="rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-900 px-3 py-2 text-xs"
        >
          <option value={1}>1-Hop Neighborhood</option>
          <option value={2}>2-Hop Neighborhood</option>
          <option value={3}>3-Hop Neighborhood</option>
        </select>
        <button type="submit" className="rounded-md bg-blue-600 hover:bg-blue-700 text-white text-xs font-semibold px-4 py-2">
          Explore Graph
        </button>
      </form>

      {error && <div className="p-3 rounded bg-rose-50 text-rose-700 text-xs">{error}</div>}

      {network && (
        <div className="space-y-3">
          <div className="flex gap-4 text-xs text-slate-600 dark:text-slate-300">
            <span>Root: <strong className="font-mono">{network.root_entity_id}</strong></span>
            <span>Nodes: <strong>{network.summary?.node_count}</strong></span>
            <span>Edges: <strong>{network.summary?.edge_count}</strong></span>
            <span>Engine: <strong>{network.summary?.backend}</strong></span>
          </div>
          <GraphExplorerCanvas
            nodes={network.nodes || []}
            edges={network.edges || []}
            onSelectEntity={(nextId) => {
              setEntityId(nextId);
              loadGraph(nextId, depth);
            }}
          />
        </div>
      )}
    </div>
  );
}
