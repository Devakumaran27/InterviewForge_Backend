import { ErrorStateCard } from "@/components/feedback/ErrorStateCard";
import { AppShell } from "@/components/layout/AppShell";

export function NotFoundPage() {
  return (
    <AppShell title="Page Not Found">
      <ErrorStateCard kind="not_found" />
    </AppShell>
  );
}
