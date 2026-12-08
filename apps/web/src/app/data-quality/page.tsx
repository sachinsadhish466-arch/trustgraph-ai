"use client";

import React, { useEffect, useState } from "react";
import { apiFetch } from "@/lib/api";

export default function DataQualityPage() {
  const [data, setData] = useState<any | null>(null);
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const load = () => {
    apiFetch("/data-quality")
      .then(setData)
      .catch((e) => setErr(e.message));
  };

  useEffect(() => {
    load();
  }, []);

  const runDrift = async () => {
    setErr(null);
    setMsg(null);
    try {
      const res = await apiFetch("/data-quality/run-drift", { method: "POST" });
      setMsg(
        `Drift analysis completed (${res.current_rows} recent vs ${res.reference_rows} baseline rows). Drifted features: ${res.drifted_feature_count}.`
      );
      load();
    } catch (e: any) {
      setErr(e.message);
    }
  };

  const uploadCsv = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setErr(null);
    setMsg(null);
    try {
      const fd = new FormData();
      fd.append("file", file);
      const res = await apiFetch("/ingest/banking/csv", {
        method: "POST",
        body: fd,
      });
      setMsg(
        `CSV processed: ${res.valid_count}/${res.total_records} valid, ${res.schema_violations} schema violations routed to DLQ.`
      );
      load();
    } catch (e: any) {
      setErr(e.message);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold">Data Quality, DLQ & Drift Monitoring</h1>
          <p className="text-sm text-slate-500 dark:text-slate-400">
            Schema validation reports, Dead-Letter Queue events, CSV batch ingestion, and Evidently feature drift checks.
          </p>
        </div>
        <div className="flex items-center gap-3">
          <label className="cursor-pointer rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-900 px-3 py-2 text-xs font-medium">
            Upload Banking CSV
            <input type="file" accept=".csv" onChange={uploadCsv} className="hidden" />
          </label>
          <button
            onClick={runDrift}
            className="rounded-md bg-blue-600 hover:bg-blue-700 text-white text-xs font-semibold px-4 py-2"
          >
            Run Evidently Drift Check
          </button>
        </div>
      </div>

      {msg && <div className="p-3 rounded bg-emerald-50 text-emerald-700 text-xs">{msg}</div>}
      {err && <div className="p-3 rounded bg-rose-50 text-rose-700 text-xs">{err}</div>}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 overflow-x-auto">
          <div className="px-4 py-3 border-b border-slate-200 dark:border-slate-800 text-sm font-semibold">
            Batch & Ingestion Quality Reports
          </div>
          <table className="w-full text-xs text-left">
            <thead className="bg-slate-50 dark:bg-navy-950 text-slate-500 uppercase">
              <tr>
                <th className="px-3 py-2">Domain</th>
                <th className="px-3 py-2 text-right">Valid / Total</th>
                <th className="px-3 py-2 text-right">Duplicates</th>
                <th className="px-3 py-2 text-right">Violations</th>
                <th className="px-3 py-2 text-right">Quality</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {(data?.reports || []).map((r: any) => (
                <tr key={r.report_id}>
                  <td className="px-3 py-2 uppercase font-semibold">{r.domain}</td>
                  <td className="px-3 py-2 text-right tabular-nums">
                    {r.valid_records} / {r.total_records}
                  </td>
                  <td className="px-3 py-2 text-right tabular-nums">{r.duplicate_records}</td>
                  <td className="px-3 py-2 text-right tabular-nums">{r.schema_violations}</td>
                  <td className="px-3 py-2 text-right font-semibold">{r.quality_score}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-5 space-y-3">
          <h2 className="text-sm font-semibold">Dead-Letter Queue (Failed / Invalid Events)</h2>
          {(data?.dead_letter_events || []).length ? (
            <div className="space-y-2 max-h-64 overflow-y-auto text-xs">
              {data.dead_letter_events.map((d: any) => (
                <div key={d.dlq_id} className="p-2.5 rounded bg-rose-50/70 dark:bg-rose-950/30">
                  <div className="flex justify-between font-mono font-semibold">
                    <span>{d.dlq_id}</span>
                    <span>{d.domain} / {d.source}</span>
                  </div>
                  <div className="text-rose-700 dark:text-rose-300 mt-1">{d.error_message}</div>
                </div>
              ))}
            </div>
          ) : (
            <p className="text-xs text-slate-500">Zero dead-letter events recorded.</p>
          )}
        </div>
      </div>

      {data?.drift_summary && (
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold">Latest Feature Drift Summary (KS-Test + Evidently)</h2>
            <span className="text-xs text-slate-500">
              Drifted Features: {data.drift_summary.drifted_feature_count}
            </span>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
            {(data.drift_summary.feature_drift || []).slice(0, 8).map((f: any) => (
              <div key={f.feature} className="p-2.5 rounded bg-slate-50 dark:bg-navy-950">
                <div className="font-mono font-semibold truncate">{f.feature}</div>
                <div className="text-[11px] text-slate-500">
                  KS={f.ks_statistic} · p={f.p_value}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
