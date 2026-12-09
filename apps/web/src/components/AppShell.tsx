"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import React, { useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  BookOpen,
  Bot,
  Building2,
  Database,
  FileSearch,
  Landmark,
  Layers,
  LogOut,
  Menu,
  Moon,
  Network,
  Settings,
  Share2,
  ShieldAlert,
  ShieldCheck,
  Sun,
  Users,
  X,
} from "lucide-react";
import { AuthUser, clearAuthSession, getStoredToken, getStoredUser } from "@/lib/api";

const NAV_GROUPS = [
  {
    label: "Executive & Banking",
    items: [
      { href: "/", label: "Executive Overview", icon: BarChart3 },
      { href: "/banking", label: "Banking Risk", icon: Landmark },
      { href: "/banking/transactions", label: "Transaction Monitoring", icon: Activity },
      { href: "/banking/accounts", label: "Account Intelligence", icon: Users },
      { href: "/cases", label: "AML Investigation", icon: ShieldAlert },
    ],
  },
  {
    label: "Graph Intelligence",
    items: [
      { href: "/graph", label: "Entity Graph Explorer", icon: Share2 },
      { href: "/networks", label: "Suspicious Networks", icon: Network },
    ],
  },
  {
    label: "Insurance & Lending",
    items: [
      { href: "/insurance", label: "Insurance Claims", icon: ShieldCheck },
      { href: "/insurance/investigations", label: "Claims Investigation", icon: FileSearch },
      { href: "/lending", label: "Lending & NBFC Risk", icon: Building2 },
    ],
  },
  {
    label: "Copilot & Knowledge",
    items: [
      { href: "/copilot", label: "AI Investigation Copilot", icon: Bot },
      { href: "/knowledge-base", label: "Policy Knowledge Base", icon: BookOpen },
    ],
  },
  {
    label: "MLOps & Governance",
    items: [
      { href: "/models", label: "Model Performance", icon: Layers },
      { href: "/models/registry", label: "Model Registry", icon: Database },
      { href: "/data-quality", label: "Data Quality & Drift", icon: Activity },
      { href: "/admin/users", label: "User & Role Admin", icon: Users },
      { href: "/audit-logs", label: "Audit Log Viewer", icon: FileSearch },
      { href: "/settings", label: "System Settings", icon: Settings },
    ],
  },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const router = useRouter();
  const [user, setUser] = useState<AuthUser | null>(null);
  const [dark, setDark] = useState(false);
  const [ready, setReady] = useState(false);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  useEffect(() => {
    const savedTheme = localStorage.getItem("trustgraph_theme");
    const isDark = savedTheme === "dark";
    setDark(isDark);
    document.documentElement.classList.toggle("dark", isDark);

    if (pathname === "/login") {
      setReady(true);
      return;
    }
    const tok = getStoredToken();
    const u = getStoredUser();
    if (!tok || !u) {
      router.replace("/login");
      return;
    }
    setUser(u);
    setReady(true);
  }, [pathname, router]);

  const toggleTheme = () => {
    const next = !dark;
    setDark(next);
    localStorage.setItem("trustgraph_theme", next ? "dark" : "light");
    document.documentElement.classList.toggle("dark", next);
  };

  if (pathname === "/login") {
    return <>{children}</>;
  }

  if (!ready) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-slate-50 dark:bg-navy-950 text-slate-600 dark:text-slate-300 text-sm">
        Initializing TRUSTGRAPH AI session...
      </div>
    );
  }

  return (
    <div className="min-h-screen flex bg-slate-50 dark:bg-navy-950 text-slate-900 dark:text-slate-100">
      {mobileNavOpen && (
        <div className="fixed inset-0 z-40 flex md:hidden">
          <div className="fixed inset-0 bg-slate-900/60" onClick={() => setMobileNavOpen(false)} />
          <aside className="relative z-50 w-64 bg-navy-900 text-slate-100 flex flex-col h-full">
            <div className="px-5 py-4 border-b border-navy-700 flex items-center justify-between">
              <div>
                <div className="text-sm font-bold tracking-wide text-white">TRUSTGRAPH AI</div>
                <div className="text-[11px] text-slate-400">Enterprise Fraud Intelligence</div>
              </div>
              <button
                onClick={() => setMobileNavOpen(false)}
                aria-label="Close navigation menu"
                className="p-1 rounded text-slate-400 hover:text-white"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <nav className="flex-1 overflow-y-auto px-3 py-4 space-y-5">
              {NAV_GROUPS.map((group) => (
                <div key={group.label}>
                  <div className="px-2.5 text-[10px] font-semibold uppercase tracking-wider text-slate-400 mb-1.5">
                    {group.label}
                  </div>
                  <div className="space-y-0.5">
                    {group.items.map((item) => {
                      const Icon = item.icon;
                      const active = pathname === item.href;
                      return (
                        <Link
                          key={item.href}
                          href={item.href}
                          onClick={() => setMobileNavOpen(false)}
                          className={`flex items-center gap-2.5 px-2.5 py-1.5 rounded-md text-xs font-medium transition-colors ${
                            active
                              ? "bg-blue-600 text-white"
                              : "text-slate-300 hover:bg-navy-800 hover:text-white"
                          }`}
                        >
                          <Icon className="w-3.5 h-3.5 shrink-0" />
                          <span>{item.label}</span>
                        </Link>
                      );
                    })}
                  </div>
                </div>
              ))}
            </nav>
          </aside>
        </div>
      )}

      <aside className="w-64 shrink-0 border-r border-slate-200 dark:border-slate-800 bg-navy-900 text-slate-100 hidden md:flex flex-col">
        <div className="px-5 py-4 border-b border-navy-700">
          <div className="text-sm font-bold tracking-wide text-white">TRUSTGRAPH AI</div>
          <div className="text-[11px] text-slate-400">Enterprise Fraud Intelligence</div>
        </div>
        <nav className="flex-1 overflow-y-auto px-3 py-4 space-y-5">
          {NAV_GROUPS.map((group) => (
            <div key={group.label}>
              <div className="px-2.5 text-[10px] font-semibold uppercase tracking-wider text-slate-400 mb-1.5">
                {group.label}
              </div>
              <div className="space-y-0.5">
                {group.items.map((item) => {
                  const Icon = item.icon;
                  const active = pathname === item.href;
                  return (
                    <Link
                      key={item.href}
                      href={item.href}
                      className={`flex items-center gap-2.5 px-2.5 py-1.5 rounded-md text-xs font-medium transition-colors ${
                        active
                          ? "bg-blue-600 text-white"
                          : "text-slate-300 hover:bg-navy-800 hover:text-white"
                      }`}
                    >
                      <Icon className="w-3.5 h-3.5 shrink-0" />
                      <span>{item.label}</span>
                    </Link>
                  );
                })}
              </div>
            </div>
          ))}
        </nav>
      </aside>

      <div className="flex-1 flex flex-col min-w-0">
        <header className="h-14 border-b border-slate-200 dark:border-slate-800 bg-white dark:bg-navy-900 px-4 md:px-6 flex items-center justify-between gap-2">
          <div className="flex items-center gap-2.5 min-w-0">
            <button
              onClick={() => setMobileNavOpen(true)}
              aria-label="Open navigation menu"
              className="md:hidden p-1.5 rounded-md border border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300"
            >
              <Menu className="w-4 h-4" />
            </button>
            <span className="text-xs font-medium px-2.5 py-1 rounded bg-slate-100 dark:bg-navy-800 text-slate-700 dark:text-slate-300 truncate">
              Tenant: {user?.tenant_id}
            </span>
            <span className="hidden sm:inline-flex text-[10px] font-semibold uppercase tracking-wider px-2 py-0.5 rounded border border-amber-300 dark:border-amber-700 bg-amber-50 dark:bg-amber-950/40 text-amber-800 dark:text-amber-300">
              Synthetic Portfolio Demo
            </span>
          </div>
          <div className="flex items-center gap-3">
            <button
              onClick={toggleTheme}
              aria-label="Toggle dark mode"
              className="p-2 rounded-md border border-slate-200 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-navy-800"
            >
              {dark ? <Sun className="w-4 h-4 text-amber-400" /> : <Moon className="w-4 h-4 text-slate-600" />}
            </button>
            <div className="text-right hidden sm:block">
              <div className="text-xs font-semibold">{user?.full_name}</div>
              <div className="text-[11px] text-slate-500 dark:text-slate-400">{user?.role}</div>
            </div>
            <button
              onClick={() => {
                clearAuthSession();
                router.push("/login");
              }}
              className="inline-flex items-center gap-1.5 text-xs font-medium px-3 py-1.5 rounded-md border border-slate-200 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-navy-800"
            >
              <LogOut className="w-3.5 h-3.5" />
              Sign out
            </button>
          </div>
        </header>
        <main className="flex-1 p-6 overflow-y-auto">{children}</main>
      </div>
    </div>
  );
}
