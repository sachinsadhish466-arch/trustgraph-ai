"use client";

import React, { useEffect, useState } from "react";
import { apiFetch } from "@/lib/api";

export default function KnowledgeBasePage() {
  const [query, setQuery] = useState("");
  const [docs, setDocs] = useState<any[]>([]);
  const [searchResults, setSearchResults] = useState<any[] | null>(null);

  useEffect(() => {
    apiFetch<{ documents: any[] }>("/knowledge-base").then((r) => setDocs(r.documents || []));
  }, []);

  const search = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) {
      setSearchResults(null);
      return;
    }
    const r = await apiFetch<{ results: any[] }>(`/knowledge-base?q=${encodeURIComponent(query)}`);
    setSearchResults(r.results || []);
  };

  const displayed = searchResults ?? docs;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold">Regulatory & Compliance Knowledge Base</h1>
        <p className="text-sm text-slate-500 dark:text-slate-400">
          FAISS-indexed RBI, FIU-IND, IRDAI, and Enterprise Governance documents with full version & publication metadata.
        </p>
      </div>

      <form onSubmit={search} className="flex gap-2 max-w-xl">
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Semantic search across RBI, IRDAI, FIU-IND policies..."
          className="flex-1 rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-navy-900 px-3 py-2 text-xs"
        />
        <button type="submit" className="rounded-md bg-blue-600 text-white text-xs font-semibold px-4 py-2">
          Search FAISS
        </button>
      </form>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {displayed.map((d) => (
          <div key={d.doc_id} className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 p-5 space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="font-mono font-semibold text-blue-700 dark:text-blue-400">{d.doc_id}</span>
              <span className="px-2 py-0.5 rounded bg-slate-100 dark:bg-navy-800 text-[11px] font-medium">
                {d.regulator} · {d.version}
              </span>
            </div>
            <h3 className="text-sm font-bold">{d.title}</h3>
            <p className="text-xs text-slate-600 dark:text-slate-300 leading-relaxed">
              {d.content || d.excerpt}
            </p>
            <div className="text-[11px] text-slate-500 pt-1">
              Source: {d.source} · Published: {d.publication_date}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
