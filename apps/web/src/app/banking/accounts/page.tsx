"use client";

import React, { useEffect, useState } from "react";
import { apiFetch, formatINR } from "@/lib/api";
import { RiskBadge, StatusBadge } from "@/components/RiskBadge";

export default function AccountIntelligencePage() {
  const [accountId, setAccountId] = useState("");
  const [data, setData] = useState<any | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadAccount = async (target: string) => {
    if (!target.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const res = await apiFetch(`/accounts/${encodeURIComponent(target.trim())}/intelligence`);
      setData(res);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    const params = typeof window !== "undefined" ? new URLSearchParams(window.location.search) : null;
    const req = params?.get("account");
    if (req) {
      setAccountId(req);
      loadAccount(req);
      return;
    }
    apiFetch("/graph/suspicious-networks")
      .then((r) => {
        const seed = r.mule_hubs?.[0]?.account_token || "acct_c00_0001";
        setAccountId(seed);
        return loadAccount(seed);
      })
      .catch(() => {
        setAccountId("acct_c00_0001");
        loadAccount("acct_c00_0001");
      });
  }, []);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold">Account Intelligence & Behavioral Profile</h1>
        <p className="text-sm text-slate-500 dark:text-slate-400">
          Inspect per-account transaction velocity, counterparty reach, Node2Vec structurally similar peers, and linked AML cases.
        </p>
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          loadAccount(accountId);
        }}
        className="flex gap-2 max-w-lg"
      >
        <input
          value={accountId}
          onChange={(e) => setAccountId(e.target.value)}
          placeholder="Account token (e.g. acct_c00_0001)..."
          className="flex-1 rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-900 px-3 py-2 text-xs font-mono"
        />
        <button
          type="submit"
          disabled={loading}
          className="rounded-md bg-blue-600 hover:bg-blue-700 text-white text-xs font-semibold px-4 py-2 disabled:opacity-50"
        >
          {loading ? "Loading..." : "Analyze Account"}
        </button>
      </form>

      {error && <div className="p-3 rounded bg-rose-50 text-rose-700 text-xs">{error}</div>}

      {data && (
        <>
          <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
            {[
              { label: "Total Transactions", val: data.summary.total_transactions },
              { label: "Outbound Volume", val: formatINR(data.summary.outbound_volume) },
              { label: "Inbound Volume", val: formatINR(data.summary.inbound_volume) },
              { label: "Unique Counterparties", val: data.summary.unique_counterparties },
              { label: "Linked AML Cases", val: data.summary.linked_cases_count },
            ].map((k) => (
              <div key={k.label} className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-4">
                <div className="text-xs text-slate-500">{k.label}</div>
                <div className="text-lg font-bold mt-1 tabular-nums">{k.val}</div>
              </div>
            ))}
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-5 space-y-3">
              <h2 className="text-sm font-semibold">Node2Vec Structurally Similar Accounts</h2>
              {(data.node2vec_similar_accounts || []).length ? (
                <div className="space-y-2 text-xs">
                  {data.node2vec_similar_accounts.map((s: any) => (
                    <button
                      key={s.account_token}
                      onClick={() => {
                        setAccountId(s.account_token);
                        loadAccount(s.account_token);
                      }}
                      className="w-full flex items-center justify-between p-2.5 rounded bg-slate-50 dark:bg-navy-950 hover:bg-blue-50 dark:hover:bg-navy-800"
                    >
                      <span className="font-mono font-semibold">{s.account_token}</span>
                      <span className="text-slate-500">
                        Cosine Sim: <strong>{s.embedding_similarity}</strong> · Deg {s.degree}
                      </span>
                    </button>
                  ))}
                </div>
              ) : (
                <p className="text-xs text-slate-500">Insufficient graph neighborhood for Node2Vec peer lookup.</p>
              )}
            </div>

            <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-5 space-y-3">
              <h2 className="text-sm font-semibold">Linked Investigation Cases & Observed Identifiers</h2>
              <div className="text-xs text-slate-500 space-y-1">
                <div>Devices: <span className="font-mono">{data.summary.devices_observed.join(", ") || "None"}</span></div>
                <div>IPs: <span className="font-mono">{data.summary.ips_observed.join(", ") || "None"}</span></div>
              </div>
              <div className="space-y-2 pt-2 text-xs">
                {(data.linked_cases || []).length ? (
                  data.linked_cases.map((c: any) => (
                    <div key={c.case_id} className="flex items-center justify-between p-2.5 rounded bg-slate-50 dark:bg-navy-950">
                      <span className="font-mono font-semibold">{c.case_id}</span>
                      <div className="flex items-center gap-2">
                        <RiskBadge band={c.priority} />
                        <StatusBadge status={c.status} />
                      </div>
                    </div>
                  ))
                ) : (
                  <p className="text-xs text-slate-500">No investigation cases opened directly against this subject token.</p>
                )}
              </div>
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 overflow-x-auto">
            <div className="px-5 py-3 border-b border-slate-200 dark:border-slate-800 text-sm font-semibold">
              Recent Counterparty Activity ({data.recent_transactions?.length || 0})
            </div>
            <table className="w-full text-xs text-left">
              <thead className="bg-slate-50 dark:bg-navy-950 text-slate-500 uppercase">
                <tr>
                  <th className="px-4 py-2.5">Tx ID</th>
                  <th className="px-4 py-2.5">Direction</th>
                  <th className="px-4 py-2.5">Counterparty</th>
                  <th className="px-4 py-2.5">Channel</th>
                  <th className="px-4 py-2.5 text-right">Amount</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {(data.recent_transactions || []).map((t: any) => (
                  <tr key={t.transaction_id}>
                    <td className="px-4 py-2 font-mono">{t.transaction_id}</td>
                    <td className="px-4 py-2 font-semibold">{t.direction}</td>
                    <td className="px-4 py-2 font-mono">{t.counterparty}</td>
                    <td className="px-4 py-2">{t.transaction_type}</td>
                    <td className="px-4 py-2 text-right tabular-nums">{formatINR(t.amount)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
