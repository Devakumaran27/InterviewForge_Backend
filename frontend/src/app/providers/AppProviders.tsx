import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { useEffect, useState, type ReactNode } from "react";
import { Toaster } from "sonner";
import { ErrorBoundary } from "@/components/feedback/ErrorBoundary";
import { appEnv } from "@/config/env";
import { cleanupAuthListener, initAuthListener, restoreAuthSession } from "@/stores/authStore";
import { applyThemeClass, useThemeStore } from "@/stores/themeStore";

export function AppProviders({ children }: { children: ReactNode }) {
  const [queryClient] = useState(
    () =>
      new QueryClient({
        defaultOptions: {
          queries: { retry: 1, refetchOnWindowFocus: false },
        },
      })
  );
  const resolved = useThemeStore((s) => s.resolved);
  const syncSystem = useThemeStore((s) => s.syncSystem);

  useEffect(() => {
    applyThemeClass(resolved);
  }, [resolved]);

  useEffect(() => {
    const mq = window.matchMedia?.("(prefers-color-scheme: dark)");
    if (!mq) return;
    const handler = () => syncSystem();
    mq.addEventListener("change", handler);
    return () => mq.removeEventListener("change", handler);
  }, [syncSystem]);

  useEffect(() => {
    if (!appEnv.VITE_ENABLE_OAUTH) return;
    if (window.location.pathname === "/auth/callback") {
      initAuthListener();
      return () => cleanupAuthListener();
    }
    void restoreAuthSession();
    return () => cleanupAuthListener();
  }, []);

  return (
    <ErrorBoundary>
      <QueryClientProvider client={queryClient}>
        {children}
        <Toaster richColors position="top-right" theme={resolved} />
      </QueryClientProvider>
    </ErrorBoundary>
  );
}
