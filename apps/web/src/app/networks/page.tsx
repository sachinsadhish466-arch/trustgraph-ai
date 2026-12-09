"use client";

import Link from "next/link";
import React, { useEffect, useState } from "react";
import { apiFetch } from "@/lib/api";

export default function SuspiciousNetworksPage() {
  const [data, setData] = useState<any | null>(null);
  const [commData, setCommData] = useState<any | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([apiFetch("/graph/suspicious-networks"), apiFetch("/graph/communities")])
      .then(([netRes, commRes]) => {
        setData(netRes);
        setCommData(commRes);
      })
      .catch((e: any) => setError(e.message || "Failed to load suspicious networks"));
  }, []);

  if (error) {
    return <div className="p-3 rounded bg-rose-50 text-rose-700 text-xs">{error}</div>;
  }
  if (!data) {
    return <div className="text-sm text-slate-500">Analyzing entity graph rings and mule hubs...</div>;
  }

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-bold">Suspicious Network Intelligence</h1>
          <p className="text-sm text-slate-500 dark:text-slate-400">
            Graph-detected money-mule fan-in hubs, circular layering flows, shared device rings, and shared payout clusters.
          </p>
        </div>
        <div className="text-xs text-slate-500">
          Graph Scale: {data.graph_stats?.total_nodes} nodes / {data.graph_stats?.total_edges} edges
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-5 space-y-3">
          <h2 className="text-sm font-semibold">Potential Money-Mule Fan-In Hubs</h2>
          <div className="space-y-2 text-xs">
            {(data.mule_hubs || []).map((m: any) => (
              <div key={m.account_token} className="flex items-center justify-between p-2.5 rounded bg-slate-50 dark:bg-navy-950">
                <div>
                  <span className="font-mono font-semibold">{m.account_token}</span>
                  <div className="text-[11px] text-slate-500">
                    {m.unique_inbound_senders} inbound senders · {m.unique_outbound_receivers} outbound receivers
                  </div>
                </div>
                <div className="flex items-center gap-3">
                  <Link
                    href={`/banking/accounts?account=${encodeURIComponent(m.account_token)}`}
                    className="text-slate-600 dark:text-slate-300 hover:underline font-medium"
                  >
                    Profile
                  </Link>
                  <Link
                    href={`/graph?entity=${encodeURIComponent(m.account_token)}`}
                    className="text-blue-600 dark:text-blue-400 hover:underline font-medium"
                  >
                    Inspect
                  </Link>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-5 space-y-3">
          <h2 className="text-sm font-semibold">Shared Device Clusters</h2>
          <div className="space-y-2 text-xs">
            {(data.shared_device_rings || []).map((d: any) => (
              <div key={d.device_token} className="p-2.5 rounded bg-slate-50 dark:bg-navy-950">
                <div className="flex justify-between font-semibold">
                  <span className="font-mono">{d.device_token}</span>
                  <span>{d.linked_accounts} linked accounts</span>
                </div>
                <div className="text-[11px] text-slate-500 font-mono mt-1 truncate">
                  {d.accounts.join(", ")}
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-5 space-y-3">
          <h2 className="text-sm font-semibold">Detected Circular Fund Flows (3-Hop Cycles)</h2>
          <div className="space-y-2 text-xs">
            {(data.circular_flows || []).length ? (
              data.circular_flows.map((cyc: string[], i: number) => (
                <div key={i} className="p-2.5 rounded bg-rose-50/70 dark:bg-rose-950/30 font-mono">
                  {cyc.join(" → ")} → {cyc[0]}
                </div>
              ))
            ) : (
              <p className="text-slate-500">No 3-hop circular loops detected in current window.</p>
            )}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-5 space-y-3">
          <h2 className="text-sm font-semibold">Insurance Shared Payment Account Clusters</h2>
          <div className="space-y-2 text-xs">
            {(data.insurance_payment_clusters || []).map((c: any) => (
              <div key={c.payment_account_token} className="p-2.5 rounded bg-slate-50 dark:bg-navy-950">
                <div className="flex justify-between font-semibold">
                  <span className="font-mono">{c.payment_account_token}</span>
                  <span>{c.linked_claimants} distinct claimants</span>
                </div>
                <div className="text-[11px] text-slate-500 font-mono mt-1 truncate">
                  {c.claimants.join(", ")}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {commData && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-5 space-y-3">
            <h2 className="text-sm font-semibold">PageRank Centrality Hubs</h2>
            <div className="space-y-2 text-xs">
              {(commData.top_pagerank || []).slice(0, 8).map((p: any) => (
                <div key={p.entity_id} className="flex items-center justify-between p-2 rounded bg-slate-50 dark:bg-navy-950">
                  <span className="font-mono font-semibold">{p.entity_id} ({p.entity_type})</span>
                  <span>PR: {p.pagerank} · Deg {p.degree}</span>
                </div>
              ))}
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-5 space-y-3">
            <h2 className="text-sm font-semibold">Modularity Detected Graph Communities</h2>
            <div className="space-y-2 text-xs">
              {(commData.communities || []).slice(0, 6).map((c: any) => (
                <div key={c.community_id} className="p-2.5 rounded bg-slate-50 dark:bg-navy-950">
                  <div className="flex justify-between font-semibold">
                    <span>{c.community_id}</span>
                    <span>{c.size} nodes · Density {c.density}</span>
                  </div>
                  <div className="text-[11px] text-slate-500 font-mono mt-1 truncate">
                    {c.sample_members.join(", ")}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
