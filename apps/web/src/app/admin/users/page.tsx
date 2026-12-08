"use client";

import React, { useEffect, useState } from "react";
import { apiFetch } from "@/lib/api";

export default function UserAdminPage() {
  const [users, setUsers] = useState<any[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [msg, setMsg] = useState<string | null>(null);
  const [form, setForm] = useState({
    email: "",
    full_name: "",
    role: "Fraud Analyst",
    password: "TrustGraph@NewUser1",
  });

  const load = () => {
    apiFetch<{ items: any[] }>("/users")
      .then((r) => setUsers(r.items || []))
      .catch((e) => setError(e.message));
  };

  useEffect(() => {
    load();
  }, []);

  const createUser = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setMsg(null);
    try {
      await apiFetch("/users", { method: "POST", body: JSON.stringify(form) });
      setMsg(`Created user ${form.email}`);
      setForm({ ...form, email: "", full_name: "" });
      load();
    } catch (e: any) {
      setError(e.message);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold">User & Role Administration</h1>
        <p className="text-sm text-slate-500 dark:text-slate-400">
          Manage enterprise RBAC roles (Administrator only).
        </p>
      </div>
      {error && <div className="p-3 rounded bg-rose-50 text-rose-700 text-xs">{error}</div>}
      {msg && <div className="p-3 rounded bg-emerald-50 text-emerald-700 text-xs">{msg}</div>}

      <form onSubmit={createUser} className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-5 grid grid-cols-1 sm:grid-cols-5 gap-3 text-xs">
        <input
          required
          placeholder="Email"
          value={form.email}
          onChange={(e) => setForm({ ...form, email: e.target.value })}
          className="rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-2.5 py-2"
        />
        <input
          required
          placeholder="Full Name"
          value={form.full_name}
          onChange={(e) => setForm({ ...form, full_name: e.target.value })}
          className="rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-2.5 py-2"
        />
        <select
          value={form.role}
          onChange={(e) => setForm({ ...form, role: e.target.value })}
          className="rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-2.5 py-2"
        >
          <option>Administrator</option>
          <option>Fraud Analyst</option>
          <option>Senior Investigator</option>
          <option>Risk Manager</option>
          <option>Compliance Reviewer</option>
          <option>Auditor</option>
        </select>
        <input
          type="password"
          required
          value={form.password}
          onChange={(e) => setForm({ ...form, password: e.target.value })}
          className="rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-2.5 py-2"
        />
        <button type="submit" className="rounded bg-blue-600 hover:bg-blue-700 text-white font-semibold px-4 py-2">
          Provision User
        </button>
      </form>

      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 overflow-x-auto">
        <table className="w-full text-xs text-left">
          <thead className="bg-slate-50 dark:bg-navy-950 text-slate-500 uppercase">
            <tr>
              <th className="px-4 py-2.5">Name</th>
              <th className="px-4 py-2.5">Email</th>
              <th className="px-4 py-2.5">Role</th>
              <th className="px-4 py-2.5">Status</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
            {users.map((u) => (
              <tr key={u.user_id}>
                <td className="px-4 py-2.5 font-medium">{u.full_name}</td>
                <td className="px-4 py-2.5 font-mono">{u.email}</td>
                <td className="px-4 py-2.5">{u.role}</td>
                <td className="px-4 py-2.5">{u.is_active ? "Active" : "Disabled"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
