"use client";

import React, { useEffect, useState } from "react";
import { apiFetch, formatINR } from "@/lib/api";
import { RiskBadge } from "@/components/RiskBadge";

export default function BankingRiskPage() {
  const [txs, setTxs] = useState<any[]>([]);
  const [scoringResult, setScoringResult] = useState<any | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const [form, setForm] = useState({
    transaction_id: `tx_live_${Date.now().toString().slice(-6)}`,
    sender_account_token: "acct_c00_0001",
    receiver_account_token: "acct_mule_c02_00",
    amount: 72000,
    transaction_type: "UPI_P2P",
    payment_channel: "MOBILE_APP",
    device_token: "dev_ring_c02_00",
    ip_token: "ip_ring_c02_00",
    beneficiary_age: 1,
  });

  const loadTxs = () => {
    apiFetch<{ items: any[] }>("/transactions?limit=25")
      .then((r) => setTxs(r.items || []))
      .catch((e) => setError(e.message));
  };

  useEffect(() => {
    loadTxs();
  }, []);

  const scoreLive = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    setError(null);
    try {
      const res = await apiFetch("/transactions/score", {
        method: "POST",
        body: JSON.stringify({
          ...form,
          amount: Number(form.amount),
          beneficiary_age: Number(form.beneficiary_age),
          timestamp: new Date().toISOString(),
          currency: "INR",
          transaction_status: "COMPLETED",
        }),
      });
      setScoringResult(res);
      setForm((f) => ({ ...f, transaction_id: `tx_live_${Date.now().toString().slice(-6)}` }));
      loadTxs();
    } catch (err: any) {
      setError(err.message);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold">Banking & Financial Crime Risk Dashboard</h1>
        <p className="text-sm text-slate-500 dark:text-slate-400">
          Real-time UPI/IMPS/NEFT scoring with calibrated LightGBM+XGBoost, Isolation Forest, Rules & Graph intelligence.
        </p>
      </div>

      {error && <div className="p-3 rounded bg-rose-50 text-rose-700 text-xs">{error}</div>}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <form
          onSubmit={scoreLive}
          className="lg:col-span-5 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-5 space-y-3"
        >
          <h2 className="text-sm font-semibold">Live Transaction Risk Simulation</h2>
          <div className="grid grid-cols-2 gap-3 text-xs">
            <div>
              <label className="block text-slate-500 mb-1">Transaction ID</label>
              <input
                value={form.transaction_id}
                onChange={(e) => setForm({ ...form, transaction_id: e.target.value })}
                className="w-full rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-2.5 py-1.5"
              />
            </div>
            <div>
              <label className="block text-slate-500 mb-1">Amount (INR)</label>
              <input
                type="number"
                value={form.amount}
                onChange={(e) => setForm({ ...form, amount: Number(e.target.value) })}
                className="w-full rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-2.5 py-1.5"
              />
            </div>
            <div>
              <label className="block text-slate-500 mb-1">Sender Token</label>
              <input
                value={form.sender_account_token}
                onChange={(e) => setForm({ ...form, sender_account_token: e.target.value })}
                className="w-full rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-2.5 py-1.5"
              />
            </div>
            <div>
              <label className="block text-slate-500 mb-1">Receiver Token</label>
              <input
                value={form.receiver_account_token}
                onChange={(e) => setForm({ ...form, receiver_account_token: e.target.value })}
                className="w-full rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-2.5 py-1.5"
              />
            </div>
            <div>
              <label className="block text-slate-500 mb-1">Channel Type</label>
              <select
                value={form.transaction_type}
                onChange={(e) => setForm({ ...form, transaction_type: e.target.value })}
                className="w-full rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-2.5 py-1.5"
              >
                <option value="UPI_P2P">UPI_P2P</option>
                <option value="UPI_P2M">UPI_P2M</option>
                <option value="IMPS">IMPS</option>
                <option value="NEFT">NEFT</option>
                <option value="RTGS">RTGS</option>
              </select>
            </div>
            <div>
              <label className="block text-slate-500 mb-1">Beneficiary Age (days)</label>
              <input
                type="number"
                value={form.beneficiary_age}
                onChange={(e) => setForm({ ...form, beneficiary_age: Number(e.target.value) })}
                className="w-full rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-2.5 py-1.5"
              />
            </div>
          </div>
          <button
            type="submit"
            disabled={submitting}
            className="w-full rounded-md bg-blue-600 hover:bg-blue-700 text-white text-xs font-semibold py-2"
          >
            {submitting ? "Scoring..." : "Run Real-Time Risk Assessment"}
          </button>
        </form>

        <div className="lg:col-span-7 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-5 space-y-3">
          <h2 className="text-sm font-semibold">Assessment Output & SHAP Drivers</h2>
          {scoringResult ? (
            <div className="space-y-3 text-xs">
              <div className="flex items-center justify-between">
                <div>
                  <span className="font-mono font-semibold">{scoringResult.assessment_id}</span>
                  <span className="ml-2 text-slate-500">({scoringResult.latency_ms} ms)</span>
                </div>
                <div className="flex items-center gap-2">
                  <span className="text-base font-bold">{scoringResult.risk_score}/100</span>
                  <RiskBadge band={scoringResult.risk_band} />
                </div>
              </div>
              <p className="text-slate-600 dark:text-slate-300">{scoringResult.recommended_next_step}</p>
              {scoringResult.case_id && (
                <div className="p-2 rounded bg-amber-50 dark:bg-amber-950/40 text-amber-800 dark:text-amber-300 font-medium">
                  Investigation Case Created: {scoringResult.case_id}
                </div>
              )}
              <div className="grid grid-cols-2 gap-2">
                {(scoringResult.explanation?.top_shap_features || []).map((f: any) => (
                  <div key={f.feature} className="flex justify-between p-2 rounded bg-slate-50 dark:bg-navy-950">
                    <span className="font-mono truncate">{f.feature}</span>
                    <span className="font-semibold">{f.shap_impact}</span>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <p className="text-xs text-slate-500">
              Submit a synthetic transaction on the left to inspect calibrated model probability, SHAP attribution, matched rules, and graph indicators.
            </p>
          )}
        </div>
      </div>

      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 overflow-hidden">
        <div className="px-5 py-3 border-b border-slate-200 dark:border-slate-800 text-sm font-semibold">
          Recent Banking Transactions
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="bg-slate-50 dark:bg-navy-950 text-slate-500 uppercase">
              <tr>
                <th className="px-4 py-2.5">Tx ID</th>
                <th className="px-4 py-2.5">Sender → Receiver</th>
                <th className="px-4 py-2.5">Type</th>
                <th className="px-4 py-2.5 text-right">Amount</th>
                <th className="px-4 py-2.5">Assessment</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {txs.map((t) => (
                <tr key={t.transaction_id}>
                  <td className="px-4 py-2 font-mono font-semibold">{t.transaction_id}</td>
                  <td className="px-4 py-2 font-mono">
                    {t.sender_account_token} → {t.receiver_account_token}
                  </td>
                  <td className="px-4 py-2">{t.transaction_type}</td>
                  <td className="px-4 py-2 text-right tabular-nums">{formatINR(t.amount)}</td>
                  <td className="px-4 py-2">
                    {t.assessment ? (
                      <div className="flex items-center gap-2">
                        <RiskBadge band={t.assessment.risk_band} />
                        <span>{t.assessment.risk_score}</span>
                      </div>
                    ) : (
                      <span className="text-slate-400">Seeded</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
