"use client";

import React, { useEffect, useState } from "react";
import { apiFetch } from "@/lib/api";
import { StatusBadge } from "@/components/RiskBadge";

export default function ModelRegistryPage() {
  const [models, setModels] = useState<any[]>([]);
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const load = () => {
    apiFetch<{ items: any[] }>("/models")
      .then((r) => setModels(r.items || []))
      .catch((e) => setErr(e.message));
  };

  useEffect(() => {
    load();
  }, []);

  const changeStage = async (modelId: string, stage: string) => {
    setMsg(null);
    setErr(null);
    try {
      const r = await apiFetch(`/models/${modelId}/promote`, {
        method: "POST",
        body: JSON.stringify({
          stage,
          reason: `Governance transition to ${stage} from Model Registry console`,
        }),
      });
      setMsg(`Updated ${r.model_name} (${r.version}) to stage ${r.stage}.`);
      load();
    } catch (e: any) {
      setErr(e.message);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold">Model Registry & Rollback Governance</h1>
        <p className="text-sm text-slate-500 dark:text-slate-400">
          Models must satisfy &gt;85% test accuracy and &ge;80% precision, recall, and F1 before promotion to APPROVED.
        </p>
      </div>
      {msg && <div className="p-3 rounded bg-emerald-50 text-emerald-700 text-xs">{msg}</div>}
      {err && <div className="p-3 rounded bg-rose-50 text-rose-700 text-xs">{err}</div>}

      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 overflow-x-auto">
        <table className="w-full text-xs text-left">
          <thead className="bg-slate-50 dark:bg-navy-950 text-slate-500 uppercase">
            <tr>
              <th className="px-4 py-2.5">Model Name</th>
              <th className="px-4 py-2.5">Domain</th>
              <th className="px-4 py-2.5">Version</th>
              <th className="px-4 py-2.5">Stage</th>
              <th className="px-4 py-2.5">Gate</th>
              <th className="px-4 py-2.5 text-right">Accuracy / F1</th>
              <th className="px-4 py-2.5 text-right">Governance Actions</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
            {models.map((m) => (
              <tr key={m.model_id}>
                <td className="px-4 py-2.5 font-mono font-semibold">{m.model_name}</td>
                <td className="px-4 py-2.5 uppercase">{m.domain}</td>
                <td className="px-4 py-2.5 font-mono">{m.version}</td>
                <td className="px-4 py-2.5">
                  <StatusBadge status={m.stage} />
                </td>
                <td className="px-4 py-2.5">
                  {m.promotion_gate_passed ? (
                    <span className="text-emerald-600 font-semibold">PASSED</span>
                  ) : (
                    <span className="text-rose-600 font-semibold">BLOCKED</span>
                  )}
                </td>
                <td className="px-4 py-2.5 text-right tabular-nums">
                  {m.headline_metrics?.accuracy
                    ? `${(m.headline_metrics.accuracy * 100).toFixed(1)}% / ${(m.headline_metrics.f1_score * 100).toFixed(1)}%`
                    : "—"}
                </td>
                <td className="px-4 py-2.5 text-right space-x-2">
                  <button
                    onClick={() => changeStage(m.model_id, "APPROVED")}
                    className="px-2.5 py-1 rounded bg-emerald-600 hover:bg-emerald-700 text-white text-[11px] font-medium"
                  >
                    Approve / Rollback
                  </button>
                  <button
                    onClick={() => changeStage(m.model_id, "ARCHIVED")}
                    className="px-2.5 py-1 rounded border border-slate-300 dark:border-slate-700 text-[11px]"
                  >
                    Archive
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
