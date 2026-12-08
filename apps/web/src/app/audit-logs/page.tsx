"use client";

import React, { useEffect, useState } from "react";
import { apiFetch } from "@/lib/api";

export default function AuditLogsPage() {
  const [logs, setLogs] = useState<any[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    apiFetch<{ items: any[] }>("/audit-logs?limit=150")
      .then((r) => setLogs(r.items || []))
      .catch((e) => setError(e.message));
  }, []);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold">Immutable Audit Log Viewer</h1>
        <p className="text-sm text-slate-500 dark:text-slate-400">
          Complete attribution of logins, case dispositions, model promotions, copilot queries, and configuration changes.
        </p>
      </div>
      {error && <div className="p-3 rounded bg-rose-50 text-rose-700 text-xs">{error}</div>}

      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 overflow-x-auto">
        <table className="w-full text-xs text-left">
          <thead className="bg-slate-50 dark:bg-navy-950 text-slate-500 uppercase">
            <tr>
              <th className="px-4 py-2.5">Timestamp</th>
              <th className="px-4 py-2.5">Actor</th>
              <th className="px-4 py-2.5">Role</th>
              <th className="px-4 py-2.5">Action</th>
              <th className="px-4 py-2.5">Resource</th>
              <th className="px-4 py-2.5">Request ID</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
            {logs.map((l) => (
              <tr key={l.audit_id}>
                <td className="px-4 py-2 whitespace-nowrap">{new Date(l.created_at).toLocaleString()}</td>
                <td className="px-4 py-2 font-mono">{l.actor_email}</td>
                <td className="px-4 py-2">{l.actor_role}</td>
                <td className="px-4 py-2 font-semibold">{l.action}</td>
                <td className="px-4 py-2 font-mono">
                  {l.resource_type}: {l.resource_id}
                </td>
                <td className="px-4 py-2 font-mono text-[11px] text-slate-500">{l.request_id}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
