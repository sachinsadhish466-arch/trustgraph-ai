"use client";

import React, { useEffect, useState } from "react";
import { apiFetch, formatINR } from "@/lib/api";
import { RiskBadge } from "@/components/RiskBadge";

export default function LendingRiskPage() {
  const [loans, setLoans] = useState<any[]>([]);
  const [res, setRes] = useState<any | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [form, setForm] = useState({
    application_id: `loan_live_${Date.now().toString().slice(-5)}`,
    applicant_token: "app_cust_c00_001",
    loan_type: "PERSONAL_LOAN",
    requested_amount: 480000,
    income_band: "BAND_LOW",
    device_token: "ldev_ring_c02_00",
    bank_account_token: "lbank_ring_c02_00",
    introducer_token: "intro_ring_c02_00",
  });

  const load = () => {
    apiFetch<{ items: any[] }>("/loan-applications?limit=25")
      .then((r) => setLoans(r.items || []))
      .catch((e) => setError(e.message));
  };

  useEffect(() => {
    load();
  }, []);

  const scoreLoan = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    try {
      const out = await apiFetch("/loan-applications/score", {
        method: "POST",
        body: JSON.stringify({
          ...form,
          requested_amount: Number(form.requested_amount),
          application_timestamp: new Date().toISOString(),
          document_hashes: ["sha256_kyc_demo_01"],
        }),
      });
      setRes(out);
      setForm((f) => ({ ...f, application_id: `loan_live_${Date.now().toString().slice(-5)}` }));
      load();
    } catch (err: any) {
      setError(err.message);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold">Lending & NBFC Risk Intelligence</h1>
        <p className="text-sm text-slate-500 dark:text-slate-400">
          Repeated applications, identity-to-bank consistency, document reuse, and introducer cluster scoring (protected-attribute free).
        </p>
      </div>
      {error && <div className="p-3 rounded bg-rose-50 text-rose-700 text-xs">{error}</div>}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <form
          onSubmit={scoreLoan}
          className="lg:col-span-5 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-5 space-y-3 text-xs"
        >
          <h2 className="text-sm font-semibold">Evaluate Loan Application Risk</h2>
          <div className="grid grid-cols-2 gap-3">
            <input
              value={form.application_id}
              onChange={(e) => setForm({ ...form, application_id: e.target.value })}
              className="rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-2.5 py-1.5"
            />
            <input
              type="number"
              value={form.requested_amount}
              onChange={(e) => setForm({ ...form, requested_amount: Number(e.target.value) })}
              className="rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-2.5 py-1.5"
            />
            <select
              value={form.income_band}
              onChange={(e) => setForm({ ...form, income_band: e.target.value })}
              className="rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-2.5 py-1.5"
            >
              <option value="BAND_LOW">BAND_LOW</option>
              <option value="BAND_LOWER_MID">BAND_LOWER_MID</option>
              <option value="BAND_MID">BAND_MID</option>
              <option value="BAND_UPPER_MID">BAND_UPPER_MID</option>
              <option value="BAND_HIGH">BAND_HIGH</option>
            </select>
            <input
              value={form.introducer_token}
              onChange={(e) => setForm({ ...form, introducer_token: e.target.value })}
              className="rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-2.5 py-1.5"
            />
            <input
              value={form.device_token}
              onChange={(e) => setForm({ ...form, device_token: e.target.value })}
              className="rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-2.5 py-1.5"
            />
            <input
              value={form.bank_account_token}
              onChange={(e) => setForm({ ...form, bank_account_token: e.target.value })}
              className="rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-2.5 py-1.5"
            />
          </div>
          <button type="submit" className="w-full rounded-md bg-blue-600 hover:bg-blue-700 text-white font-semibold py-2">
            Score Loan Application
          </button>
        </form>

        <div className="lg:col-span-7 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-5 text-xs space-y-2">
          <h2 className="text-sm font-semibold">Application Risk Result</h2>
          {res ? (
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <span className="font-mono font-semibold">{res.assessment_id}</span>
                <div className="flex items-center gap-2">
                  <span className="text-base font-bold">{res.risk_score}/100</span>
                  <RiskBadge band={res.risk_band} />
                </div>
              </div>
              <p className="text-slate-600 dark:text-slate-300">{res.recommended_next_step}</p>
              <p className="text-slate-500">{res.explanation?.summary}</p>
            </div>
          ) : (
            <p className="text-slate-500">Submit a loan application check to inspect risk score, fairness-governed SHAP features, and introducer network flags.</p>
          )}
        </div>
      </div>

      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 overflow-x-auto">
        <table className="w-full text-xs text-left">
          <thead className="bg-slate-50 dark:bg-navy-950 text-slate-500 uppercase">
            <tr>
              <th className="px-4 py-2.5">App ID</th>
              <th className="px-4 py-2.5">Loan Type</th>
              <th className="px-4 py-2.5">Income Band</th>
              <th className="px-4 py-2.5">Introducer</th>
              <th className="px-4 py-2.5 text-right">Requested</th>
              <th className="px-4 py-2.5">Risk</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
            {loans.map((ln) => (
              <tr key={ln.application_id}>
                <td className="px-4 py-2 font-mono font-semibold">{ln.application_id}</td>
                <td className="px-4 py-2">{ln.loan_type}</td>
                <td className="px-4 py-2">{ln.income_band}</td>
                <td className="px-4 py-2 font-mono">{ln.introducer_token || "—"}</td>
                <td className="px-4 py-2 text-right tabular-nums">{formatINR(ln.requested_amount)}</td>
                <td className="px-4 py-2">
                  {ln.assessment ? <RiskBadge band={ln.assessment.risk_band} /> : <span className="text-slate-400">Seeded</span>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
