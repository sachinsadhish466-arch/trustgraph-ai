"use client";

import React, { useEffect, useState } from "react";
import { apiFetch } from "@/lib/api";
import { CalibrationSvgChart, HorizontalBarChart } from "@/components/Charts";
import { StatusBadge } from "@/components/RiskBadge";

export default function ModelPerformancePage() {
  const [models, setModels] = useState<any[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [perf, setPerf] = useState<any | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setLoading(true);
    apiFetch<{ items: any[] }>("/models")
      .then((r) => {
        setModels(r.items || []);
        if (r.items?.length) setSelectedId(r.items[0].model_id);
        else setLoading(false);
      })
      .catch((e: any) => {
        setError(e.message || "Failed to load models");
        setLoading(false);
      });
  }, []);

  useEffect(() => {
    if (selectedId) {
      setLoading(true);
      setError(null);
      apiFetch(`/models/${selectedId}/performance`)
        .then((res) => setPerf(res))
        .catch((e: any) => setError(e.message || "Failed to load model performance"))
        .finally(() => setLoading(false));
    }
  }, [selectedId]);

  const evalData = perf?.evaluation;
  const comparisons = evalData?.comparisons || {};
  const hybrid = comparisons.hybrid_graph_ml;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold">Model Performance & Evaluation Dashboard</h1>
          <p className="text-sm text-slate-500 dark:text-slate-400">
            Measured holdout metrics ({evalData?.split_strategy || "unseen-entity v1 splits"}) comparing Rules, Logistic Regression, Random Forest, XGBoost, LightGBM, and Hybrid Graph+ML.
          </p>
        </div>
        <select
          value={selectedId || ""}
          onChange={(e) => setSelectedId(e.target.value)}
          className="rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-900 px-3 py-2 text-xs font-medium"
        >
          {models.map((m) => (
            <option key={m.model_id} value={m.model_id}>
              {m.model_name} ({m.version}) — {m.stage}
            </option>
          ))}
        </select>
      </div>

      {error && <div className="p-3 rounded bg-rose-50 text-rose-700 text-xs">{error}</div>}
      {loading && !perf && <div className="text-sm text-slate-500">Loading model evaluation metrics...</div>}

      {perf && hybrid && (
        <>
          <div className="grid grid-cols-2 sm:grid-cols-6 gap-3">
            {[
              { label: "Accuracy", val: `${(hybrid.accuracy * 100).toFixed(2)}%` },
              { label: "Precision", val: `${(hybrid.precision * 100).toFixed(2)}%` },
              { label: "Recall", val: `${(hybrid.recall * 100).toFixed(2)}%` },
              { label: "F1-Score", val: `${(hybrid.f1_score * 100).toFixed(2)}%` },
              { label: "ROC-AUC", val: hybrid.roc_auc.toFixed(4) },
              { label: "Brier Score", val: hybrid.brier_score.toFixed(4) },
            ].map((k) => (
              <div key={k.label} className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-4">
                <div className="text-xs text-slate-500">{k.label}</div>
                <div className="text-xl font-bold mt-1 tabular-nums">{k.val}</div>
              </div>
            ))}
          </div>

          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 overflow-x-auto">
            <div className="px-5 py-3 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
              <span className="text-sm font-semibold">Baseline vs Hybrid Model Comparison</span>
              <StatusBadge status={perf.promotion_gate_passed ? "APPROVED" : "REJECTED"} />
            </div>
            <table className="w-full text-xs text-left">
              <thead className="bg-slate-50 dark:bg-navy-950 text-slate-500 uppercase">
                <tr>
                  <th className="px-4 py-2.5">Algorithm</th>
                  <th className="px-4 py-2.5 text-right">Accuracy</th>
                  <th className="px-4 py-2.5 text-right">Precision</th>
                  <th className="px-4 py-2.5 text-right">Recall</th>
                  <th className="px-4 py-2.5 text-right">F1</th>
                  <th className="px-4 py-2.5 text-right">ROC-AUC</th>
                  <th className="px-4 py-2.5 text-right">PR-AUC</th>
                  <th className="px-4 py-2.5 text-right">FPR</th>
                  <th className="px-4 py-2.5 text-right">Brier</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {Object.entries(comparisons).map(([name, m]: [string, any]) => (
                  <tr key={name}>
                    <td className="px-4 py-2 font-mono font-semibold">{name}</td>
                    <td className="px-4 py-2 text-right tabular-nums">{(m.accuracy * 100).toFixed(2)}%</td>
                    <td className="px-4 py-2 text-right tabular-nums">{(m.precision * 100).toFixed(2)}%</td>
                    <td className="px-4 py-2 text-right tabular-nums">{(m.recall * 100).toFixed(2)}%</td>
                    <td className="px-4 py-2 text-right tabular-nums">{(m.f1_score * 100).toFixed(2)}%</td>
                    <td className="px-4 py-2 text-right tabular-nums">{m.roc_auc.toFixed(4)}</td>
                    <td className="px-4 py-2 text-right tabular-nums">{m.pr_auc.toFixed(4)}</td>
                    <td className="px-4 py-2 text-right tabular-nums">{m.false_positive_rate.toFixed(4)}</td>
                    <td className="px-4 py-2 text-right tabular-nums">{m.brier_score.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            <div className="lg:col-span-2 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-5 space-y-4">
              <h3 className="text-sm font-semibold">Global Feature Importance (LightGBM Gain)</h3>
              <HorizontalBarChart
                items={(evalData?.feature_importance || []).slice(0, 8).map((f: any) => ({
                  label: f.feature,
                  value: f.importance,
                  colorClass: "bg-indigo-600",
                }))}
              />
            </div>

            <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-5 space-y-4">
              <h3 className="text-sm font-semibold">Calibration & Confusion Matrix</h3>
              <CalibrationSvgChart points={hybrid.calibration_curve || []} />
              <div className="grid grid-cols-2 gap-2 text-xs pt-2">
                <div className="p-2 rounded bg-slate-50 dark:bg-navy-950">TN: <strong>{hybrid.confusion_matrix?.tn}</strong></div>
                <div className="p-2 rounded bg-slate-50 dark:bg-navy-950">FP: <strong>{hybrid.confusion_matrix?.fp}</strong></div>
                <div className="p-2 rounded bg-slate-50 dark:bg-navy-950">FN: <strong>{hybrid.confusion_matrix?.fn}</strong></div>
                <div className="p-2 rounded bg-slate-50 dark:bg-navy-950">TP: <strong>{hybrid.confusion_matrix?.tp}</strong></div>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
