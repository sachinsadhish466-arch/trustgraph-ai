"use client";

import React, { useEffect, useState } from "react";
import { apiFetch } from "@/lib/api";

export default function SystemSettingsPage() {
  const [settings, setSettings] = useState<any | null>(null);
  const [lowMax, setLowMax] = useState(34.99);
  const [medMax, setMedMax] = useState(64.99);
  const [highMax, setHighMax] = useState(84.99);
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    apiFetch("/settings").then((s) => {
      setSettings(s);
      setLowMax(s.risk_bands.low_max);
      setMedMax(s.risk_bands.medium_max);
      setHighMax(s.risk_bands.high_max);
    });
  }, []);

  const saveBands = async (e: React.FormEvent) => {
    e.preventDefault();
    setMsg(null);
    setErr(null);
    try {
      await apiFetch("/settings", {
        method: "PATCH",
        body: JSON.stringify({
          risk_band_low_max: Number(lowMax),
          risk_band_medium_max: Number(medMax),
          risk_band_high_max: Number(highMax),
        }),
      });
      setMsg("Risk band thresholds updated and recorded in audit log.");
    } catch (e: any) {
      setErr(e.message);
    }
  };

  if (!settings) return <div className="text-sm text-slate-500">Loading settings...</div>;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold">System & Risk Band Configuration</h1>
        <p className="text-sm text-slate-500 dark:text-slate-400">
          Inspect active runtime adapters and configure risk scoring thresholds.
        </p>
      </div>
      {msg && <div className="p-3 rounded bg-emerald-50 text-emerald-700 text-xs">{msg}</div>}
      {err && <div className="p-3 rounded bg-rose-50 text-rose-700 text-xs">{err}</div>}

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-5 space-y-2 text-xs">
          <h2 className="text-sm font-semibold mb-2">Runtime Infrastructure Adapters</h2>
          <div>Environment: <strong>{settings.app_env}</strong></div>
          <div>LLM Provider: <strong>{settings.llm_provider}</strong></div>
          <div>Neo4j Enabled: <strong>{String(settings.neo4j_enabled)}</strong></div>
          <div>Kafka/Redpanda Enabled: <strong>{String(settings.kafka_enabled)}</strong></div>
          <div>Redis Enabled: <strong>{String(settings.redis_enabled)}</strong></div>
          <div>Tenant: <strong>{settings.tenant?.name}</strong></div>
        </div>

        <form onSubmit={saveBands} className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-5 space-y-3 text-xs">
          <h2 className="text-sm font-semibold">Configurable Risk Band Cutoffs (0–100)</h2>
          <div className="grid grid-cols-3 gap-3">
            <div>
              <label className="block text-slate-500 mb-1">LOW Max</label>
              <input
                type="number"
                step="0.01"
                value={lowMax}
                onChange={(e) => setLowMax(Number(e.target.value))}
                className="w-full rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-2.5 py-1.5"
              />
            </div>
            <div>
              <label className="block text-slate-500 mb-1">MEDIUM Max</label>
              <input
                type="number"
                step="0.01"
                value={medMax}
                onChange={(e) => setMedMax(Number(e.target.value))}
                className="w-full rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-2.5 py-1.5"
              />
            </div>
            <div>
              <label className="block text-slate-500 mb-1">HIGH Max</label>
              <input
                type="number"
                step="0.01"
                value={highMax}
                onChange={(e) => setHighMax(Number(e.target.value))}
                className="w-full rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-2.5 py-1.5"
              />
            </div>
          </div>
          <button type="submit" className="rounded-md bg-blue-600 hover:bg-blue-700 text-white font-semibold px-4 py-2">
            Update Risk Thresholds
          </button>
        </form>
      </div>
    </div>
  );
}
