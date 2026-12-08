"use client";

import { CaseWorkbenchView } from "@/components/CaseWorkbenchView";

export default function AmlCasesPage() {
  return (
    <CaseWorkbenchView
      domainFilter="banking"
      title="AML & Banking Investigation Workbench"
      subtitle="Prioritized banking fraud & money-mule alerts with SHAP drivers, graph evidence, Copilot briefs, and reviewer sign-off."
    />
  );
}
