"use client";

import { useRouter } from "next/navigation";
import React, { useEffect, useState } from "react";
import { API_BASE, apiFetch, saveAuthSession } from "@/lib/api";

const DEMO_ACCOUNTS = [
  { label: "Senior Investigator", email: "investigator@trustgraph.ai", pw: "TrustGraph@Investigator1" },
  { label: "Fraud Analyst", email: "analyst@trustgraph.ai", pw: "TrustGraph@Analyst1" },
  { label: "Risk Manager", email: "riskmanager@trustgraph.ai", pw: "TrustGraph@RiskMgr1" },
  { label: "Compliance Reviewer", email: "compliance@trustgraph.ai", pw: "TrustGraph@Compliance1" },
  { label: "Administrator", email: "admin@trustgraph.ai", pw: "TrustGraph@Admin1" },
  { label: "Auditor", email: "auditor@trustgraph.ai", pw: "TrustGraph@Auditor1" },
];

export default function LoginPage() {
  const router = useRouter();
  const [email, setEmail] = useState("investigator@trustgraph.ai");
  const [password, setPassword] = useState("TrustGraph@Investigator1");
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    const rootUrl = API_BASE.replace(/\/api\/v1\/?$/, "");
    fetch(`${rootUrl}/health/live`).catch(() => {});
  }, []);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    try {
      const res = await apiFetch("/auth/login", {
        method: "POST",
        body: JSON.stringify({ email, password }),
      });
      saveAuthSession(res.access_token, res.user);
      router.push("/");
    } catch (err: any) {
      setError(err.message || "Authentication failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen flex items-center justify-center bg-navy-950 p-4">
      <div className="w-full max-w-md rounded-2xl border border-navy-700 bg-navy-900 p-8 shadow-2xl text-white space-y-6">
        <div>
          <div className="text-xs font-semibold uppercase tracking-widest text-blue-400">
            Enterprise Fraud & Risk Decision Platform
          </div>
          <h1 className="text-2xl font-bold mt-1">TRUSTGRAPH AI</h1>
          <p className="text-xs text-slate-400 mt-1">
            Detect Earlier. Investigate Smarter. Protect Every Transaction.
          </p>
          <p className="mt-2 rounded border border-amber-700/50 bg-amber-950/30 px-2.5 py-1 text-[11px] text-amber-200">
            Synthetic Portfolio &amp; Engineering Demonstrator — simulated datasets only; not a live bank production system.
          </p>
        </div>

        {error && (
          <div className="rounded-md border border-rose-500/40 bg-rose-950/60 px-3 py-2 text-xs text-rose-200">
            {error}
          </div>
        )}

        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label htmlFor="login-email" className="block text-xs font-medium text-slate-300 mb-1">Enterprise Email</label>
            <input
              id="login-email"
              name="email"
              type="email"
              autoComplete="username"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              className="w-full rounded-lg border border-navy-700 bg-navy-950 px-3 py-2 text-sm text-white"
            />
          </div>
          <div>
            <label htmlFor="login-password" className="block text-xs font-medium text-slate-300 mb-1">Password</label>
            <input
              id="login-password"
              name="password"
              type="password"
              autoComplete="current-password"
              required
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="w-full rounded-lg border border-navy-700 bg-navy-950 px-3 py-2 text-sm text-white"
            />
          </div>
          <button
            type="submit"
            disabled={loading}
            className="w-full rounded-lg bg-blue-600 hover:bg-blue-500 py-2.5 text-sm font-semibold text-white transition-colors disabled:opacity-50"
          >
            {loading ? "Signing in (waking server if idle)..." : "Sign in to Workspace"}
          </button>
          <p className="text-[11px] text-slate-400 text-center">
            Hosted on Render free tier — first sign-in after 15m idle may take ~45–60s.
          </p>
        </form>

        <div className="pt-4 border-t border-navy-800 space-y-2">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Quick Demo Role Presets
          </div>
          <div className="grid grid-cols-2 gap-1.5">
            {DEMO_ACCOUNTS.map((acc) => (
              <button
                key={acc.email}
                type="button"
                onClick={() => {
                  setEmail(acc.email);
                  setPassword(acc.pw);
                }}
                className="text-left px-2.5 py-1.5 rounded bg-navy-950 hover:bg-navy-800 border border-navy-800 text-[11px] text-slate-300"
              >
                {acc.label}
              </button>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
