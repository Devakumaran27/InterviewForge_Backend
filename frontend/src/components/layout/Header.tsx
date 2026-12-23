import { Menu, Moon, Sun, Wifi, WifiOff } from "lucide-react";
import { UserProfileControl } from "@/components/auth/UserProfileControl";
import { Badge } from "@/components/ui/Badge";
import { appEnv } from "@/config/env";
import { useSessionStore } from "@/stores/sessionStore";
import { useThemeStore } from "@/stores/themeStore";

interface HeaderProps {
  title: string;
  onOpenMobileMenu: () => void;
  backendHealthy?: boolean;
}

export function Header({ title, onOpenMobileMenu, backendHealthy = true }: HeaderProps) {
  const resolved = useThemeStore((s) => s.resolved);
  const setPreference = useThemeStore((s) => s.setPreference);
  const interviewId = useSessionStore((s) => s.interviewId);

  const toggleTheme = () => setPreference(resolved === "dark" ? "light" : "dark");

  return (
    <header className="glass-card sticky top-0 z-30 flex h-16 items-center justify-between gap-3 border-b border-[var(--border)] px-4 lg:px-6">
      <div className="flex items-center gap-3 min-w-0">
        <button
          type="button"
          onClick={onOpenMobileMenu}
          aria-label="Open navigation menu"
          className="rounded-xl p-2 text-[var(--text-primary)] hover:bg-[var(--surface-muted)] lg:hidden"
        >
          <Menu className="h-5 w-5" />
        </button>
        <h1 className="truncate text-lg font-bold text-[var(--text-primary)]">{title}</h1>
      </div>

      <div className="flex items-center gap-2">
        {appEnv.VITE_ENABLE_MOCKS && (
          <Badge tone="warning" data-testid="offline-demo-badge" className="whitespace-nowrap">
            <span className="sm:hidden">Demo</span>
            <span className="hidden sm:inline">Offline Demo Mode</span>
          </Badge>
        )}
        <Badge tone={interviewId ? "success" : "neutral"} className="hidden sm:inline-flex">
          {interviewId ? "Session Active" : "No Session"}
        </Badge>
        <Badge tone={backendHealthy ? "accent" : "error"} className="hidden md:inline-flex">
          {backendHealthy ? <Wifi className="h-3 w-3" /> : <WifiOff className="h-3 w-3" />}
          {appEnv.VITE_ENABLE_MOCKS ? "Mock API" : backendHealthy ? "API Online" : "API Offline"}
        </Badge>
        <button
          type="button"
          onClick={toggleTheme}
          aria-label={`Switch to ${resolved === "dark" ? "light" : "dark"} theme`}
          className="rounded-xl border border-[var(--border)] bg-[var(--surface)] p-2 text-[var(--text-primary)] hover:bg-[var(--surface-muted)]"
        >
          {resolved === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
        </button>
        <UserProfileControl />
      </div>
    </header>
  );
}
