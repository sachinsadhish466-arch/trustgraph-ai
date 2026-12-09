"use client";

import React, { useEffect, useState } from "react";
import { apiFetch, formatINR } from "@/lib/api";
import { RiskBadge } from "@/components/RiskBadge";

export default function InsuranceDashboardPage() {
  const [claims, setClaims] = useState<any[]>([]);
  const [res, setRes] = useState<any | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [form, setForm] = useState({
    claim_id: `clm_live_${Date.now().toString().slice(-5)}`,
    policy_token: "pol_c00_001",
    claimant_token: "clm_cust_c00_001",
    provider_token: "prov_coll_c02_00",
    agent_token: "agt_coll_c02_00",
    claim_type: "HEALTH_HOSPITALIZATION",
    claim_amount: 245000,
    payment_account_token: "pay_ring_c02_00",
    doc_hash: "sha256_demo_invoice_001",
  });

  const load = () => {
    apiFetch<{ items: any[] }>("/claims?limit=25")
      .then((r) => setClaims(r.items || []))
      .catch((e) => setError(e.message));
  };

  useEffect(() => {
    load();
  }, []);

  const scoreClaim = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    try {
      const now = new Date();
      const inc = new Date(now.getTime() - 2 * 86400000);
      const polStart = new Date(now.getTime() - 9 * 86400000);
      const out = await apiFetch("/claims/score", {
        method: "POST",
        body: JSON.stringify({
          claim_id: form.claim_id,
          policy_token: form.policy_token,
          claimant_token: form.claimant_token,
          provider_token: form.provider_token,
          agent_token: form.agent_token,
          claim_type: form.claim_type,
          claim_amount: Number(form.claim_amount),
          policy_start_date: polStart.toISOString(),
          incident_date: inc.toISOString(),
          submission_date: now.toISOString(),
          payment_account_token: form.payment_account_token,
          supporting_document_hashes: [form.doc_hash],
          claim_status: "SUBMITTED",
        }),
      });
      setRes(out);
      setForm((f) => ({ ...f, claim_id: `clm_live_${Date.now().toString().slice(-5)}` }));
      load();
    } catch (err: any) {
      setError(err.message);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold">Insurance Claims Intelligence Dashboard</h1>
        <p className="text-sm text-slate-500 dark:text-slate-400">
          Duplicate document hash detection, policy-to-claim temporal checks, and hospital/garage provider cluster intelligence.
        </p>
      </div>
      {error && <div className="p-3 rounded bg-rose-50 text-rose-700 text-xs">{error}</div>}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <form
          onSubmit={scoreClaim}
          className="lg:col-span-5 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-5 space-y-3 text-xs"
        >
          <h2 className="text-sm font-semibold">Evaluate Insurance Claim Risk</h2>
          <div className="grid grid-cols-2 gap-3">
            <input
              value={form.claim_id}
              onChange={(e) => setForm({ ...form, claim_id: e.target.value })}
              placeholder="Claim ID"
              className="rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-2.5 py-1.5"
            />
            <input
              type="number"
              value={form.claim_amount}
              onChange={(e) => setForm({ ...form, claim_amount: Number(e.target.value) })}
              placeholder="Claim Amount"
              className="rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-2.5 py-1.5"
            />
            <input
              value={form.provider_token}
              onChange={(e) => setForm({ ...form, provider_token: e.target.value })}
              placeholder="Provider Token"
              className="rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-2.5 py-1.5"
            />
            <input
              value={form.agent_token}
              onChange={(e) => setForm({ ...form, agent_token: e.target.value })}
              placeholder="Agent Token"
              className="rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-2.5 py-1.5"
            />
            <input
              value={form.payment_account_token}
              onChange={(e) => setForm({ ...form, payment_account_token: e.target.value })}
              placeholder="Payment Account"
              className="rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-2.5 py-1.5"
            />
            <input
              value={form.doc_hash}
              onChange={(e) => setForm({ ...form, doc_hash: e.target.value })}
              placeholder="Document Hash"
              className="rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-2.5 py-1.5"
            />
          </div>
          <button type="submit" className="w-full rounded-md bg-blue-600 hover:bg-blue-700 text-white font-semibold py-2">
            Score Insurance Claim
          </button>
        </form>

        <div className="lg:col-span-7 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-5 text-xs space-y-3">
          <h2 className="text-sm font-semibold">Claim Risk Indicators (Human SIU Review Required)</h2>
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
              <div className="text-slate-500">{res.explanation?.summary}</div>
            </div>
          ) : (
            <p className="text-slate-500">Submit a claim evaluation to inspect duplicate document hash, provider cluster, and SHAP explanations.</p>
          )}
        </div>
      </div>

      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 overflow-x-auto">
        <table className="w-full text-xs text-left">
          <thead className="bg-slate-50 dark:bg-navy-950 text-slate-500 uppercase">
            <tr>
              <th className="px-4 py-2.5">Claim ID</th>
              <th className="px-4 py-2.5">Type</th>
              <th className="px-4 py-2.5">Provider / Agent</th>
              <th className="px-4 py-2.5">Payment Acct</th>
              <th className="px-4 py-2.5 text-right">Amount</th>
              <th className="px-4 py-2.5">Risk</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
            {claims.map((c) => (
              <tr key={c.claim_id}>
                <td className="px-4 py-2 font-mono font-semibold">{c.claim_id}</td>
                <td className="px-4 py-2">{c.claim_type}</td>
                <td className="px-4 py-2 font-mono">
                  {c.provider_token} / {c.agent_token}
                </td>
                <td className="px-4 py-2 font-mono">{c.payment_account_token}</td>
                <td className="px-4 py-2 text-right tabular-nums">{formatINR(c.claim_amount)}</td>
                <td className="px-4 py-2">
                  {c.assessment ? <RiskBadge band={c.assessment.risk_band} /> : <span className="text-slate-400">Seeded</span>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
