"use client";

import { CaseWorkbenchView } from "@/components/CaseWorkbenchView";

export default function ClaimsInvestigationCentrePage() {
  return (
    <CaseWorkbenchView
      domainFilter="insurance"
      title="Claims Investigation Centre (SIU)"
      subtitle="Review flagged duplicate claims, suspiciously early claims, and collusive provider-agent clusters."
    />
  );
}
