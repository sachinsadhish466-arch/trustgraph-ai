"use client";

import React, { useEffect, useState } from "react";
import { apiFetch, formatINR } from "@/lib/api";
import { RiskBadge } from "@/components/RiskBadge";

export default function TransactionMonitoringPage() {
  const [accountFilter, setAccountFilter] = useState("");
  const [items, setItems] = useState<any[]>([]);
  const [streamStats, setStreamStats] = useState<any | null>(null);
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [sending, setSending] = useState(false);

  const load = () => {
    setErr(null);
    const qs = accountFilter ? `?account_token=${encodeURIComponent(accountFilter)}&limit=60` : "?limit=60";
    Promise.all([
      apiFetch<{ items: any[] }>(`/transactions${qs}`),
      apiFetch("/streaming/stats"),
    ])
      .then(([txRes, stRes]) => {
        setItems(txRes.items || []);
        setStreamStats(stRes);
      })
      .catch((e: any) => setErr(e.message || "Failed to load transactions"));
  };

  useEffect(() => {
    load();
  }, []);

  const sendStreamBurst = async () => {
    setMsg(null);
    setErr(null);
    setSending(true);
    try {
      const res = await apiFetch("/transactions/events", {
        method: "POST",
        body: JSON.stringify({
          transaction_id: `tx_stream_${Date.now().toString().slice(-6)}`,
          timestamp: new Date().toISOString(),
          sender_account_token: "acct_c00_0001",
          receiver_account_token: "acct_mule_c02_00",
          amount: 89500,
          currency: "INR",
          transaction_type: "UPI_P2P",
          payment_channel: "UPI_HANDLE",
          device_token: "dev_ring_c02_00",
          ip_token: "ip_ring_c02_00",
          beneficiary_age: 0,
          transaction_status: "COMPLETED",
        }),
      });
      setMsg(`Stream Event Status: ${res.status} (${res.assessment?.risk_band || "N/A"})`);
      load();
    } catch (e: any) {
      setErr(e.message || "Failed to publish stream event");
    } finally {
      setSending(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold">Real-Time Transaction Monitoring</h1>
          <p className="text-sm text-slate-500 dark:text-slate-400">
            Filter transactions by account token and inspect streaming ingestion throughput & alerts.
          </p>
        </div>
        <button
          onClick={sendStreamBurst}
          disabled={sending}
          className="rounded-md bg-blue-600 hover:bg-blue-700 text-white text-xs font-semibold px-4 py-2 disabled:opacity-50"
        >
          {sending ? "Publishing..." : "Publish Live Stream Event"}
        </button>
      </div>

      {err && <div className="p-3 rounded bg-rose-50 text-rose-700 text-xs">{err}</div>}
      {msg && <div className="p-3 rounded bg-blue-50 dark:bg-blue-950/40 text-xs font-medium">{msg}</div>}

      {streamStats && (
        <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
          {[
            { label: "Stream Published", val: streamStats.published },
            { label: "Processed", val: streamStats.processed },
            { label: "Duplicates Skipped", val: streamStats.duplicates_skipped },
            { label: "Retries", val: streamStats.retries },
            { label: "DLQ Routed", val: streamStats.dlq_count },
          ].map((s) => (
            <div key={s.label} className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-4">
              <div className="text-xs text-slate-500">{s.label}</div>
              <div className="text-xl font-bold mt-1">{s.val}</div>
            </div>
          ))}
        </div>
      )}

      <div className="flex gap-2">
        <input
          value={accountFilter}
          onChange={(e) => setAccountFilter(e.target.value)}
          placeholder="Filter by account token (e.g. acct_c00_0001)..."
          className="flex-1 max-w-md rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-900 px-3 py-2 text-xs"
        />
        <button onClick={load} className="rounded-md bg-navy-700 text-white text-xs font-medium px-4 py-2">
          Search
        </button>
      </div>

      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 overflow-x-auto">
        <table className="w-full text-xs text-left">
          <thead className="bg-slate-50 dark:bg-navy-950 text-slate-500 uppercase">
            <tr>
              <th className="px-4 py-2.5">Tx ID</th>
              <th className="px-4 py-2.5">Timestamp</th>
              <th className="px-4 py-2.5">Sender</th>
              <th className="px-4 py-2.5">Receiver</th>
              <th className="px-4 py-2.5">Channel</th>
              <th className="px-4 py-2.5 text-right">Amount</th>
              <th className="px-4 py-2.5">Risk</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
            {items.map((t) => (
              <tr key={t.transaction_id}>
                <td className="px-4 py-2 font-mono">{t.transaction_id}</td>
                <td className="px-4 py-2">{new Date(t.timestamp).toLocaleString()}</td>
                <td className="px-4 py-2 font-mono">{t.sender_account_token}</td>
                <td className="px-4 py-2 font-mono">{t.receiver_account_token}</td>
                <td className="px-4 py-2">{t.transaction_type}</td>
                <td className="px-4 py-2 text-right tabular-nums">{formatINR(t.amount)}</td>
                <td className="px-4 py-2">
                  {t.assessment ? <RiskBadge band={t.assessment.risk_band} /> : <span className="text-slate-400">—</span>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
