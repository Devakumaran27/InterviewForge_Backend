import { useNavigate } from "react-router-dom";
import { toast } from "sonner";
import { AppShell } from "@/components/layout/AppShell";
import { Button } from "@/components/ui/Button";
import { Card, CardDescription, CardTitle } from "@/components/ui/Card";
import { appEnv } from "@/config/env";
import { useSessionStore, type MockScenario } from "@/stores/sessionStore";
import { useThemeStore, type ThemePreference } from "@/stores/themeStore";

const THEMES: ThemePreference[] = ["light", "dark", "system"];
const SCENARIOS: MockScenario[] = [
  "in_progress",
  "not_started",
  "completed",
  "off_topic",
  "stale_question",
  "expired_token",
  "quota_exhausted",
  "backend_unavailable",
  "report_not_ready",
];

function ThemeSettingsCard() {
  const { preference, setPreference } = useThemeStore();
  return (
    <Card className="space-y-3">
      <CardTitle>Theme Preference</CardTitle>
      <CardDescription>Choose Light, Dark, or System appearance.</CardDescription>
      <div className="flex flex-wrap gap-2">
        {THEMES.map((t) => (
          <Button
            key={t}
            size="sm"
            variant={preference === t ? "primary" : "secondary"}
            onClick={() => setPreference(t)}
          >
            {t.charAt(0).toUpperCase() + t.slice(1)}
          </Button>
        ))}
      </div>
    </Card>
  );
}

function MockScenarioCard() {
  const { mockScenario, setMockScenario } = useSessionStore();
  if (!appEnv.VITE_ENABLE_MOCKS) return null;
  return (
    <Card className="space-y-3">
      <CardTitle>Offline Mock Scenario (Demo Only)</CardTitle>
      <select
        aria-label="Mock scenario"
        value={mockScenario}
        onChange={(e) => setMockScenario(e.target.value as MockScenario)}
        className="w-full rounded-xl border border-[var(--border)] bg-[var(--surface)] px-3 py-2 text-sm text-[var(--text-primary)]"
      >
        {SCENARIOS.map((s) => (
          <option key={s} value={s}>
            {s}
          </option>
        ))}
      </select>
    </Card>
  );
}

export function SettingsPage() {
  const navigate = useNavigate();
  const { interviewId, clearSession, audioPrefs, setAutoPlayQuestions } = useSessionStore();
  const handleClear = () => {
    clearSession();
    toast.info("Session cleared.");
    navigate("/access");
  };
  return (
    <AppShell title="Settings">
      <div className="mx-auto max-w-2xl space-y-5">
        <ThemeSettingsCard />
        <Card className="space-y-3">
          <CardTitle>Local Audio & Session</CardTitle>
          <label className="flex items-center gap-2 text-sm text-[var(--text-primary)]">
            <input
              type="checkbox"
              checked={audioPrefs.autoPlayQuestions}
              onChange={(e) => setAutoPlayQuestions(e.target.checked)}
            />
            Auto-play synthesized interviewer questions in Voice-to-Voice mode
          </label>
          <div className="flex items-center justify-between pt-2">
            <span className="text-xs text-[var(--text-secondary)]">
              Active Session: {interviewId ?? "None"}
            </span>
            <Button size="sm" variant="danger" onClick={handleClear}>
              Clear Session
            </Button>
          </div>
        </Card>
        <MockScenarioCard />
      </div>
    </AppShell>
  );
}
