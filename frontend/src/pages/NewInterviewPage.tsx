import { Workflow } from "lucide-react";
import { Link } from "react-router-dom";
import { AppShell } from "@/components/layout/AppShell";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { Card, CardDescription, CardTitle } from "@/components/ui/Card";

export function NewInterviewPage() {
  return (
    <AppShell title="New Interview (n8n Intake)">
      <Card className="mx-auto max-w-2xl space-y-4">
        <div className="flex items-center justify-between">
          <CardTitle className="flex items-center gap-2">
            <Workflow className="h-5 w-5 text-[var(--primary)]" /> Hiring Manager n8n Creation Flow
          </CardTitle>
          <Badge tone="primary">Server-Side Protected</Badge>
        </div>
        <CardDescription>
          New interviews are created through the Hiring Manager n8n Cloud Form Trigger, which calls{" "}
          <code>POST /interviews</code> server-side using the protected <code>X-API-Key</code>{" "}
          credential.
        </CardDescription>
        <div className="rounded-xl bg-[var(--surface-muted)] p-4 text-sm text-[var(--text-secondary)] space-y-2">
          <p>
            1. Hiring Manager submits Job Description, Seniority, and Planned Rounds (8–15) in n8n.
          </p>
          <p>
            2. Backend creates a persistent session and issues an interview-bound candidate token.
          </p>
          <p>3. Candidate enters the Interview ID and Bearer Token on the Interview Access page.</p>
        </div>
        <Link to="/access">
          <Button>Go to Interview Access</Button>
        </Link>
      </Card>
    </AppShell>
  );
}
