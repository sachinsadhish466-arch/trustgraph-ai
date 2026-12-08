"use client";

import Link from "next/link";
import React, { useEffect, useState } from "react";
import { apiFetch } from "@/lib/api";
import { HorizontalBarChart } from "@/components/Charts";
import { RiskBadge, StatusBadge } from "@/components/RiskBadge";

export default function ExecutiveOverviewPage() {
  const [data, setData] = useState<any | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    apiFetch("/overview")
      .then(setData)
      .catch((e) => setError(e.message));
  }, []);

  if (error) {
    return <div className="text-sm text-rose-600">Failed to load overview: {error}</div>;
  }
  if (!data) {
    return <div className="text-sm text-slate-500">Loading live telemetry from TRUSTGRAPH AI...</div>;
  }

  const t = data.totals;
  const bandItems = ["CRITICAL", "HIGH", "MEDIUM", "LOW"].map((b) => ({
    label: b,
    value: data.risk_band_distribution?.[b] || 0,
    colorClass:
      b === "CRITICAL"
        ? "bg-rose-600"
        : b === "HIGH"
        ? "bg-orange-500"
        : b === "MEDIUM"
        ? "bg-amber-500"
        : "bg-emerald-600",
  }));

  const domainItems = (data.domain_breakdown || []).map((d: any) => ({
    label: d.domain.toUpperCase(),
    value: d.avg_risk_score,
    suffix: " / 100",
    colorClass: "bg-blue-600",
  }));

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold">Executive Risk & Intelligence Overview</h1>
        <p className="text-sm text-slate-500 dark:text-slate-400">
          Live operational posture across Banking, Insurance Claims, and Lending verticals.
        </p>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        {[
          { label: "Banking Transactions", val: t.bank_transactions },
          { label: "Insurance Claims", val: t.insurance_claims },
          { label: "Loan Applications", val: t.loan_applications },
          { label: "Open Investigation Cases", val: t.open_cases },
          { label: "Critical Priority Cases", val: t.critical_cases },
          { label: "Total Risk Assessments", val: t.risk_assessments },
          { label: "Approved ML Models", val: t.approved_models },
        ].map((kpi) => (
          <div
            key={kpi.label}
            className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-4"
          >
            <div className="text-xs text-slate-500 dark:text-slate-400">{kpi.label}</div>
            <div className="text-2xl font-bold mt-1 tabular-nums">{kpi.val.toLocaleString()}</div>
          </div>
        ))}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-5 space-y-4">
          <h2 className="text-sm font-semibold">Risk Band Distribution (Scored Events)</h2>
          <HorizontalBarChart items={bandItems} />
        </div>
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-5 space-y-4">
          <h2 className="text-sm font-semibold">Average Risk Score by Industry Vertical</h2>
          <HorizontalBarChart items={domainItems} maxValue={100} />
        </div>
      </div>

      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
          <h2 className="text-sm font-semibold">Priority Investigation Queue</h2>
          <Link href="/cases" className="text-xs font-medium text-blue-600 dark:text-blue-400 hover:underline">
            Open AML Workbench →
          </Link>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="bg-slate-50 dark:bg-navy-950 text-slate-500 uppercase">
              <tr>
                <th className="px-4 py-2.5">Case ID</th>
                <th className="px-4 py-2.5">Vertical</th>
                <th className="px-4 py-2.5">Title</th>
                <th className="px-4 py-2.5">Priority</th>
                <th className="px-4 py-2.5">Status</th>
                <th className="px-4 py-2.5 text-right">Risk Score</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {(data.recent_high_priority_cases || []).map((c: any) => (
                <tr key={c.case_id}>
                  <td className="px-4 py-2.5 font-mono font-semibold">{c.case_id}</td>
                  <td className="px-4 py-2.5 uppercase">{c.domain}</td>
                  <td className="px-4 py-2.5 max-w-md truncate">{c.title}</td>
                  <td className="px-4 py-2.5">
                    <RiskBadge band={c.priority} />
                  </td>
                  <td className="px-4 py-2.5">
                    <StatusBadge status={c.status} />
                  </td>
                  <td className="px-4 py-2.5 text-right font-semibold tabular-nums">{c.risk_score}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
