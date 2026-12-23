import { useQueryClient } from "@tanstack/react-query";
import { LogIn, LogOut, ShieldCheck } from "lucide-react";
import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { toast } from "sonner";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { appEnv } from "@/config/env";
import { signOutOAuth, useAuthStore } from "@/stores/authStore";
import type { VerifiedAuthUser } from "@/types/auth";

function AuthenticatedUserBadge({ user }: { user: VerifiedAuthUser }) {
  const queryClient = useQueryClient();
  const navigate = useNavigate();
  const [signingOut, setSigningOut] = useState(false);
  const initial = user.email.charAt(0).toUpperCase() || "U";

  const handleLogout = async () => {
    setSigningOut(true);
    const res = await signOutOAuth(queryClient);
    setSigningOut(false);
    if (!res.ok) {
      toast.error(res.error ?? "Sign out failed.");
      return;
    }
    navigate("/", { replace: true });
  };

  return (
    <div className="flex items-center gap-2" data-testid="auth-user-profile">
      <span
        aria-hidden="true"
        className="flex h-8 w-8 items-center justify-center rounded-full bg-indigo-500/15 text-xs font-bold text-indigo-500"
      >
        {initial}
      </span>
      <span className="hidden max-w-[160px] truncate text-xs font-medium text-[var(--text-primary)] sm:inline">
        {user.email}
      </span>
      <Badge tone="success" className="hidden md:inline-flex">
        <ShieldCheck className="h-3 w-3" />
        Verified
      </Badge>
      <Button
        type="button"
        variant="ghost"
        size="sm"
        disabled={signingOut}
        onClick={handleLogout}
        aria-label="Sign out"
      >
        <LogOut className="h-4 w-4" />
        <span className="hidden sm:inline">{signingOut ? "Signing out..." : "Sign out"}</span>
      </Button>
    </div>
  );
}

export function UserProfileControl() {
  const status = useAuthStore((s) => s.status);
  const user = useAuthStore((s) => s.user);
  if (status === "authenticated" && user) {
    return <AuthenticatedUserBadge user={user} />;
  }
  if (!appEnv.VITE_ENABLE_OAUTH) {
    return null;
  }
  return (
    <Link
      to="/login"
      className="inline-flex min-h-[36px] items-center gap-1.5 rounded-xl border border-[var(--border)] bg-[var(--surface)] px-3 py-1.5 text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--surface-muted)]"
    >
      <LogIn className="h-3.5 w-3.5" />
      <span>Sign in</span>
    </Link>
  );
}
