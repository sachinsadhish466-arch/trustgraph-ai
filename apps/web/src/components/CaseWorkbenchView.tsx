"use client";

import React, { useEffect, useState } from "react";
import { apiFetch } from "@/lib/api";
import { RiskBadge, StatusBadge } from "@/components/RiskBadge";

export function CaseWorkbenchView({
  domainFilter,
  title,
  subtitle,
}: {
  domainFilter?: "banking" | "insurance" | "lending";
  title: string;
  subtitle: string;
}) {
  const [cases, setCases] = useState<any[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<any | null>(null);
  const [statusFilter, setStatusFilter] = useState<string>("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [noteContent, setNoteContent] = useState("");
  const [disposition, setDisposition] = useState(
    domainFilter === "insurance"
      ? "CLAIM_REFER_TO_SIU"
      : domainFilter === "lending"
      ? "APPLICATION_MANUAL_VERIFICATION"
      : "CONFIRMED_SUSPICIOUS_ACTIVITY"
  );
  const [caseStatus, setCaseStatus] = useState("CLOSED_CONFIRMED_RISK");
  const [rationale, setRationale] = useState("");
  const [actionMsg, setActionMsg] = useState<string | null>(null);
  const [copilotLoading, setCopilotLoading] = useState(false);

  const loadCases = async () => {
    setLoading(true);
    setError(null);
    try {
      const qs = new URLSearchParams();
      if (domainFilter) qs.set("domain", domainFilter);
      if (statusFilter) qs.set("status", statusFilter);
      const res = await apiFetch<{ items: any[] }>(`/cases?${qs.toString()}`);
      setCases(res.items || []);
      if (res.items?.length && !selectedId) {
        setSelectedId(res.items[0].case_id);
      }
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const loadDetail = async (cid: string) => {
    try {
      const d = await apiFetch(`/cases/${cid}`);
      setDetail(d);
    } catch (err: any) {
      setError(err.message);
    }
  };

  useEffect(() => {
    loadCases();
  }, [domainFilter, statusFilter]);

  useEffect(() => {
    if (selectedId) loadDetail(selectedId);
  }, [selectedId]);

  const submitNote = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedId || !noteContent.trim()) return;
    setActionMsg(null);
    try {
      await apiFetch(`/cases/${selectedId}/notes`, {
        method: "POST",
        body: JSON.stringify({ content: noteContent, note_type: "NOTE" }),
      });
      setNoteContent("");
      setActionMsg("Investigation note recorded.");
      await loadDetail(selectedId);
      await loadCases();
    } catch (err: any) {
      setError(err.message);
    }
  };

  const submitReview = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedId || !rationale.trim()) return;
    setActionMsg(null);
    try {
      await apiFetch(`/cases/${selectedId}/review`, {
        method: "POST",
        body: JSON.stringify({
          disposition,
          case_status: caseStatus,
          rationale,
        }),
      });
      setRationale("");
      setActionMsg("Reviewer disposition & audit trail saved.");
      await loadDetail(selectedId);
      await loadCases();
    } catch (err: any) {
      setError(err.message);
    }
  };

  const runCopilotSummary = async () => {
    if (!selectedId) return;
    setCopilotLoading(true);
    setActionMsg(null);
    try {
      await apiFetch("/copilot/chat", {
        method: "POST",
        body: JSON.stringify({
          question: "Generate a grounded investigation brief with evidence and regulatory citations for this case.",
          case_id: selectedId,
          domain: detail?.case?.domain,
          save_to_case: true,
        }),
      });
      setActionMsg("AI Copilot brief saved to case history (pending reviewer approval).");
      await loadDetail(selectedId);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setCopilotLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold">{title}</h1>
          <p className="text-sm text-slate-500 dark:text-slate-400">{subtitle}</p>
        </div>
        <select
          value={statusFilter}
          onChange={(e) => setStatusFilter(e.target.value)}
          className="rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-900 px-3 py-1.5 text-xs font-medium"
        >
          <option value="">All Statuses</option>
          <option value="OPEN">OPEN</option>
          <option value="IN_REVIEW">IN REVIEW</option>
          <option value="ESCALATED">ESCALATED</option>
          <option value="CLOSED_CONFIRMED_RISK">CLOSED CONFIRMED RISK</option>
          <option value="CLOSED_FALSE_POSITIVE">CLOSED FALSE POSITIVE</option>
        </select>
      </div>

      {error && (
        <div className="rounded-md border border-rose-300 bg-rose-50 dark:bg-rose-950/40 px-4 py-2.5 text-xs text-rose-700 dark:text-rose-300">
          {error}
        </div>
      )}
      {actionMsg && (
        <div className="rounded-md border border-emerald-300 bg-emerald-50 dark:bg-emerald-950/40 px-4 py-2.5 text-xs text-emerald-700 dark:text-emerald-300">
          {actionMsg}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-5 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 overflow-hidden">
          <div className="px-4 py-3 border-b border-slate-200 dark:border-slate-800 text-xs font-semibold uppercase tracking-wider text-slate-500">
            Prioritized Queue ({cases.length})
          </div>
          {loading ? (
            <div className="p-6 text-xs text-slate-500">Loading investigation cases...</div>
          ) : !cases.length ? (
            <div className="p-6 text-xs text-slate-500">No investigation cases match the active filters.</div>
          ) : (
            <div className="divide-y divide-slate-100 dark:divide-slate-800 max-h-[680px] overflow-y-auto">
              {cases.map((c) => (
                <button
                  key={c.case_id}
                  onClick={() => setSelectedId(c.case_id)}
                  className={`w-full text-left p-4 hover:bg-slate-50 dark:hover:bg-navy-800/60 transition-colors ${
                    selectedId === c.case_id ? "bg-blue-50/70 dark:bg-navy-800" : ""
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 mb-1">
                    <span className="font-mono text-xs font-semibold text-blue-700 dark:text-blue-400">
                      {c.case_id}
                    </span>
                    <div className="flex items-center gap-1.5">
                      <RiskBadge band={c.priority} />
                      <StatusBadge status={c.status} />
                    </div>
                  </div>
                  <div className="text-xs font-medium text-slate-800 dark:text-slate-200 line-clamp-2">
                    {c.title}
                  </div>
                  <div className="mt-1.5 flex items-center justify-between text-[11px] text-slate-500">
                    <span>Subject: {c.subject_token}</span>
                    <span className="font-semibold">Score: {c.risk_score}/100</span>
                  </div>
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="lg:col-span-7 space-y-5">
          {detail ? (
            <>
              <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-5 space-y-4">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-xs text-slate-500">{detail.case.case_id}</span>
                      <RiskBadge band={detail.case.priority} />
                      <StatusBadge status={detail.case.status} />
                    </div>
                    <h2 className="text-base font-bold mt-1">{detail.case.title}</h2>
                  </div>
                  <button
                    onClick={runCopilotSummary}
                    disabled={copilotLoading}
                    className="rounded-md bg-navy-700 hover:bg-navy-500 text-white text-xs font-semibold px-3 py-2 disabled:opacity-50"
                  >
                    {copilotLoading ? "Synthesizing..." : "Generate AI Copilot Brief"}
                  </button>
                </div>

                {detail.assessment && (
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-2">
                    <div className="p-3 rounded-lg bg-slate-50 dark:bg-navy-950">
                      <div className="text-[11px] text-slate-500">Fused Risk Score</div>
                      <div className="text-lg font-bold">{detail.assessment.risk_score}/100</div>
                    </div>
                    <div className="p-3 rounded-lg bg-slate-50 dark:bg-navy-950">
                      <div className="text-[11px] text-slate-500">Calibrated ML Prob</div>
                      <div className="text-lg font-bold">
                        {(detail.assessment.model_probability * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div className="p-3 rounded-lg bg-slate-50 dark:bg-navy-950">
                      <div className="text-[11px] text-slate-500">Anomaly Score</div>
                      <div className="text-lg font-bold">
                        {(detail.assessment.anomaly_score * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div className="p-3 rounded-lg bg-slate-50 dark:bg-navy-950">
                      <div className="text-[11px] text-slate-500">Model Version</div>
                      <div className="text-xs font-mono font-semibold mt-1 truncate">
                        {detail.assessment.model_version}
                      </div>
                    </div>
                  </div>
                )}

                {detail.assessment?.explanation?.top_shap_features && (
                  <div>
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">
                      SHAP Feature Attribution Drivers
                    </h3>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                      {detail.assessment.explanation.top_shap_features.map((f: any) => (
                        <div
                          key={f.feature}
                          className="flex items-center justify-between text-xs px-3 py-2 rounded bg-slate-50 dark:bg-navy-950"
                        >
                          <span className="font-mono truncate pr-2">
                            {f.feature}={f.value}
                          </span>
                          <span
                            className={`font-semibold tabular-nums ${
                              f.shap_impact >= 0 ? "text-rose-600 dark:text-rose-400" : "text-emerald-600"
                            }`}
                          >
                            {f.shap_impact >= 0 ? "+" : ""}
                            {f.shap_impact}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {(detail.assessment?.matched_rules?.length > 0 ||
                  detail.assessment?.graph_risk_indicators?.length > 0) && (
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
                    <div>
                      <h4 className="font-semibold text-slate-500 uppercase mb-1.5">Matched Rules</h4>
                      <ul className="space-y-1">
                        {(detail.assessment.matched_rules || []).map((r: any) => (
                          <li key={r.rule_id} className="p-2 rounded bg-amber-50/60 dark:bg-amber-950/30">
                            <span className="font-semibold">{r.name}</span>: {r.description}
                          </li>
                        ))}
                      </ul>
                    </div>
                    <div>
                      <h4 className="font-semibold text-slate-500 uppercase mb-1.5">Graph Risk Signals</h4>
                      <ul className="space-y-1">
                        {(detail.assessment.graph_risk_indicators || []).map((g: any, i: number) => (
                          <li key={i} className="p-2 rounded bg-blue-50/60 dark:bg-blue-950/30">
                            <span className="font-semibold">{g.indicator}</span>: {g.evidence}
                          </li>
                        ))}
                      </ul>
                    </div>
                  </div>
                )}
              </div>

              <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-5 space-y-4">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Investigation History & Evidence Notes ({detail.notes?.length || 0})
                </h3>
                <div className="space-y-2.5 max-h-60 overflow-y-auto">
                  {(detail.notes || []).map((n: any) => (
                    <div key={n.note_id} className="p-3 rounded-lg bg-slate-50 dark:bg-navy-950 text-xs space-y-1">
                      <div className="flex items-center justify-between text-[11px] text-slate-500">
                        <span className="font-semibold">{n.author_email}</span>
                        <span>{n.note_type}</span>
                      </div>
                      <div className="whitespace-pre-wrap text-slate-800 dark:text-slate-200">{n.content}</div>
                      {n.requires_approval && (
                        <div className="text-[11px] font-medium text-amber-600 dark:text-amber-400">
                          {n.approved_by_user_id
                            ? `Approved by reviewer at ${new Date(n.approved_at).toLocaleString()}`
                            : "Pending authorized human reviewer approval"}
                        </div>
                      )}
                    </div>
                  ))}
                </div>

                <form onSubmit={submitNote} className="flex gap-2">
                  <input
                    value={noteContent}
                    onChange={(e) => setNoteContent(e.target.value)}
                    placeholder="Add investigator evidence note..."
                    className="flex-1 rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-3 py-2 text-xs"
                  />
                  <button
                    type="submit"
                    className="rounded-md bg-slate-800 hover:bg-slate-700 text-white text-xs font-medium px-4 py-2"
                  >
                    Add Note
                  </button>
                </form>
              </div>

              <form
                onSubmit={submitReview}
                className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-5 space-y-3"
              >
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Authorized Reviewer Disposition (Audit Logged)
                </h3>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <select
                    value={disposition}
                    onChange={(e) => setDisposition(e.target.value)}
                    className="rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-3 py-2 text-xs"
                  >
                    <option value="CONFIRMED_SUSPICIOUS_ACTIVITY">Confirmed Suspicious Activity</option>
                    <option value="FALSE_POSITIVE_CLEARED">False Positive Cleared</option>
                    <option value="ESCALATE_TO_COMPLIANCE">Escalate to Compliance / STR Review</option>
                    <option value="HOLD_FOR_ENHANCED_DUE_DILIGENCE">Hold for Enhanced Due Diligence</option>
                    <option value="CLAIM_REFER_TO_SIU">Claim Refer to SIU</option>
                    <option value="APPLICATION_MANUAL_VERIFICATION">Loan Manual Underwriter Verification</option>
                  </select>
                  <select
                    value={caseStatus}
                    onChange={(e) => setCaseStatus(e.target.value)}
                    className="rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-3 py-2 text-xs"
                  >
                    <option value="CLOSED_CONFIRMED_RISK">Close — Confirmed Risk</option>
                    <option value="CLOSED_FALSE_POSITIVE">Close — False Positive</option>
                    <option value="ESCALATED">Escalated</option>
                    <option value="IN_REVIEW">Keep In Review</option>
                  </select>
                </div>
                <textarea
                  value={rationale}
                  onChange={(e) => setRationale(e.target.value)}
                  rows={2}
                  required
                  placeholder="Enter mandatory review rationale..."
                  className="w-full rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-3 py-2 text-xs"
                />
                <button
                  type="submit"
                  className="rounded-md bg-blue-600 hover:bg-blue-700 text-white text-xs font-semibold px-4 py-2"
                >
                  Record Reviewer Decision
                </button>
              </form>
            </>
          ) : (
            <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-10 text-center text-xs text-slate-500">
              Select a case from the queue to inspect SHAP explanations, graph evidence, and record a decision.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
