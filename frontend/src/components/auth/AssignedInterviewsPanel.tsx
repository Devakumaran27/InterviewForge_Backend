import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowRight, KeyRound, Loader2, Sparkles } from "lucide-react";
import { useState, type FormEvent } from "react";
import { toast } from "sonner";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { Card, CardDescription, CardTitle } from "@/components/ui/Card";
import {
  acceptInterviewInvitation,
  exchangeInterviewSessionToken,
  fetchMyInterviews,
  type OwnedInterviewItem,
} from "@/services/auth/ownershipApi";
import { useAuthStore } from "@/stores/authStore";
import { useSessionStore } from "@/stores/sessionStore";

function OwnedInterviewRow({
  item,
  openingId,
  onOpen,
}: {
  item: OwnedInterviewItem;
  openingId: string | null;
  onOpen: (id: string) => void;
}) {
  return (
    <div className="flex flex-col justify-between gap-3 rounded-xl border border-[var(--border)] bg-[var(--surface)] p-4 sm:flex-row sm:items-center">
      <div className="space-y-1">
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-semibold text-[var(--text-primary)]">
            {item.target_role ?? "Adaptive Technical Interview"}
          </span>
          <Badge tone={item.ownership_role === "candidate" ? "accent" : "neutral"}>
            {item.ownership_role === "candidate" ? "Candidate" : "Hiring Manager"}
          </Badge>
        </div>
        <p className="text-xs text-[var(--text-muted)]">
          <code className="font-mono">{item.interview_id}</code> • {item.seniority} •{" "}
          {item.completed_scored_rounds}/{item.planned_rounds} rounds ({item.interview_status})
        </p>
      </div>
      {item.ownership_role === "candidate" && (
        <Button
          type="button"
          size="sm"
          disabled={openingId === item.interview_id}
          onClick={() => onOpen(item.interview_id)}
        >
          {openingId === item.interview_id ? <Loader2 className="h-4 w-4 animate-spin" /> : null}
          <span>Open Interview</span>
          <ArrowRight className="h-4 w-4" />
        </Button>
      )}
    </div>
  );
}

function AcceptInviteForm({ oauthToken }: { oauthToken: string }) {
  const [inviteToken, setInviteToken] = useState("");
  const queryClient = useQueryClient();
  const acceptMutation = useMutation({
    mutationFn: (token: string) => acceptInterviewInvitation(oauthToken, token),
    onSuccess: async () => {
      setInviteToken("");
      toast.success("Invitation accepted. Interview assigned to your account.");
      await queryClient.invalidateQueries({ queryKey: ["my-interviews"] });
    },
    onError: (err: Error) => toast.error(err.message),
  });

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!inviteToken.trim() || acceptMutation.isPending) return;
    acceptMutation.mutate(inviteToken);
  };

  return (
    <Card className="space-y-3">
      <CardTitle className="flex items-center gap-2 text-base">
        <KeyRound className="h-4 w-4 text-[var(--primary)]" /> Accept Interview Invitation
      </CardTitle>
      <form onSubmit={handleSubmit} className="flex flex-col gap-2 sm:flex-row">
        <input
          type="password"
          value={inviteToken}
          onChange={(e) => setInviteToken(e.target.value)}
          placeholder="Paste single-use invitation token"
          aria-label="Invitation token"
          className="min-h-[42px] flex-1 rounded-xl border border-[var(--border)] bg-[var(--surface)] px-3 text-sm text-[var(--text-primary)]"
        />
        <Button type="submit" disabled={!inviteToken.trim() || acceptMutation.isPending}>
          {acceptMutation.isPending ? "Accepting..." : "Accept Invitation"}
        </Button>
      </form>
    </Card>
  );
}

function AssignedInterviewsCard({
  loading,
  error,
  items,
  openingId,
  onOpen,
}: {
  loading: boolean;
  error: boolean;
  items?: OwnedInterviewItem[];
  openingId: string | null;
  onOpen: (id: string) => void;
}) {
  return (
    <Card className="space-y-3">
      <CardTitle className="text-base">Your Assigned Interviews</CardTitle>
      {loading ? (
        <p className="text-sm text-[var(--text-muted)]">Loading your interviews...</p>
      ) : error ? (
        <p className="text-sm text-rose-500">Unable to load assigned interviews.</p>
      ) : !items?.length ? (
        <p className="text-sm text-[var(--text-muted)]">No interviews assigned yet.</p>
      ) : (
        <div className="space-y-2">
          {items.map((item) => (
            <OwnedInterviewRow
              key={item.interview_id}
              item={item}
              openingId={openingId}
              onOpen={onOpen}
            />
          ))}
        </div>
      )}
    </Card>
  );
}

export function AssignedInterviewsPanel() {
  const accessToken = useAuthStore((s) => s.accessToken);
  const userId = useAuthStore((s) => s.user?.userId);
  const setSession = useSessionStore((s) => s.setSession);
  const [openingId, setOpeningId] = useState<string | null>(null);

  const listQuery = useQuery({
    queryKey: ["my-interviews", userId],
    queryFn: () => fetchMyInterviews(accessToken!),
    enabled: Boolean(accessToken),
    retry: false,
  });

  const handleOpen = async (interviewId: string) => {
    if (!accessToken) return;
    setOpeningId(interviewId);
    try {
      const exchanged = await exchangeInterviewSessionToken(accessToken, interviewId);
      setSession(exchanged.interview_id, exchanged.access_token);
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Unable to open interview.");
    } finally {
      setOpeningId(null);
    }
  };

  return (
    <div className="space-y-6">
      <Card className="space-y-2">
        <CardTitle className="flex items-center gap-2 text-lg">
          <Sparkles className="h-5 w-5 text-indigo-500" /> Welcome to InterviewForge AI
        </CardTitle>
        <CardDescription>
          You do not have an active interview selected. Accept an invitation or select an assigned
          interview to get started.
        </CardDescription>
      </Card>
      {accessToken && <AcceptInviteForm oauthToken={accessToken} />}
      <AssignedInterviewsCard
        loading={listQuery.isLoading}
        error={listQuery.isError}
        items={listQuery.data}
        openingId={openingId}
        onOpen={handleOpen}
      />
    </div>
  );
}
