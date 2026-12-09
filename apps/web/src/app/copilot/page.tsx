"use client";

import React, { useEffect, useState } from "react";
import { apiFetch } from "@/lib/api";

export default function CopilotPage() {
  const [question, setQuestion] = useState(
    "Investigate money-mule indicators and summarize applicable RBI and FIU-IND obligations."
  );
  const [caseId, setCaseId] = useState("");
  const [entityId, setEntityId] = useState("");
  const [domain, setDomain] = useState<"banking" | "insurance" | "lending">("banking");
  const [saveToCase, setSaveToCase] = useState(false);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<any | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const params = typeof window !== "undefined" ? new URLSearchParams(window.location.search) : null;
    const qEntity = params?.get("entity");
    const qCase = params?.get("case_id");
    if (qCase) setCaseId(qCase);
    if (qEntity) {
      setEntityId(qEntity);
      return;
    }
    apiFetch("/cases?limit=1")
      .then((r) => {
        const first = r.items?.[0];
        if (first) {
          if (!qCase) setCaseId(first.case_id);
          setEntityId(first.subject_token || first.primary_entity_id || "acct_c00_0001");
          if (["banking", "insurance", "lending"].includes(first.domain)) {
            setDomain(first.domain);
          }
        } else {
          setEntityId("acct_c00_0001");
        }
      })
      .catch(() => setEntityId("acct_c00_0001"));
  }, []);

  const askCopilot = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    try {
      const res = await apiFetch("/copilot/chat", {
        method: "POST",
        body: JSON.stringify({
          question,
          case_id: caseId.trim() || null,
          entity_id: entityId.trim() || null,
          domain,
          save_to_case: saveToCase && Boolean(caseId.trim()),
        }),
      });
      setResult(res);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold">LangGraph Agentic Investigation Copilot</h1>
        <p className="text-sm text-slate-500 dark:text-slate-400">
          Evidence-grounded copilot using read-only DB/graph tools and FAISS regulatory RAG with mandatory human approval gates.
        </p>
      </div>

      <form
        onSubmit={askCopilot}
        className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-5 space-y-4 text-xs"
      >
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
          <div>
            <label className="block text-slate-500 mb-1">Vertical</label>
            <select
              value={domain}
              onChange={(e) => setDomain(e.target.value as any)}
              className="w-full rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-2.5 py-2"
            >
              <option value="banking">Banking</option>
              <option value="insurance">Insurance</option>
              <option value="lending">Lending</option>
            </select>
          </div>
          <div>
            <label className="block text-slate-500 mb-1">Case ID (Optional)</label>
            <input
              value={caseId}
              onChange={(e) => setCaseId(e.target.value)}
              placeholder="case_..."
              className="w-full rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-2.5 py-2 font-mono"
            />
          </div>
          <div>
            <label className="block text-slate-500 mb-1">Entity / Account / Claim ID</label>
            <input
              value={entityId}
              onChange={(e) => setEntityId(e.target.value)}
              placeholder="acct_c00_0001"
              className="w-full rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-2.5 py-2 font-mono"
            />
          </div>
        </div>

        <textarea
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          rows={3}
          required
          className="w-full rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-950 px-3 py-2 text-xs"
        />

        <div className="flex flex-wrap items-center justify-between gap-3">
          <label className="inline-flex items-center gap-2 text-slate-600 dark:text-slate-300">
            <input
              type="checkbox"
              checked={saveToCase}
              onChange={(e) => setSaveToCase(e.target.checked)}
            />
            Save grounded brief to Case History (requires human approval)
          </label>
          <button
            type="submit"
            disabled={loading}
            className="rounded-md bg-blue-600 hover:bg-blue-700 text-white font-semibold px-5 py-2 disabled:opacity-50"
          >
            {loading ? "Running LangGraph Agent..." : "Ask Investigation Copilot"}
          </button>
        </div>
      </form>

      {error && <div className="p-3 rounded bg-rose-50 text-rose-700 text-xs">{error}</div>}

      {result && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <div className="lg:col-span-8 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-5 space-y-3">
            <div className="flex items-center justify-between text-xs text-slate-500">
              <span>Intent: <strong>{result.intent}</strong></span>
              <span>Tools: {result.tools_invoked?.join(", ")}</span>
            </div>
            <div className="whitespace-pre-wrap text-xs leading-relaxed text-slate-800 dark:text-slate-200">
              {result.answer}
            </div>
          </div>

          <div className="lg:col-span-4 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-5 space-y-3">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Retrieved Policy Citations ({result.policy_citations?.length || 0})
            </h3>
            <div className="space-y-2.5 text-xs">
              {(result.policy_citations || []).map((c: any) => (
                <div key={c.doc_id} className="p-3 rounded bg-slate-50 dark:bg-navy-950 space-y-1">
                  <div className="font-semibold text-blue-700 dark:text-blue-400">
                    {c.doc_id} ({c.regulator})
                  </div>
                  <div className="font-medium">{c.title}</div>
                  <div className="text-[11px] text-slate-500">
                    {c.version} · Published {c.publication_date} · Score {c.relevance_score}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
