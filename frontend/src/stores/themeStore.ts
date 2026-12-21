import { create } from "zustand";

export type ThemePreference = "light" | "dark" | "system";
export type ResolvedTheme = "light" | "dark";

const THEME_STORAGE_KEY = "if_theme_preference";

function readStoredTheme(): ThemePreference {
  try {
    const val = window.localStorage.getItem(THEME_STORAGE_KEY);
    if (val === "light" || val === "dark" || val === "system") return val;
  } catch {
    // Ignore storage access failures in restricted environments.
  }
  return "system";
}

export function resolveTheme(pref: ThemePreference): ResolvedTheme {
  if (pref !== "system") return pref;
  if (
    typeof window !== "undefined" &&
    window.matchMedia?.("(prefers-color-scheme: dark)").matches
  ) {
    return "dark";
  }
  return "light";
}

export function applyThemeClass(resolved: ResolvedTheme): void {
  if (typeof document === "undefined") return;
  document.documentElement.classList.toggle("dark", resolved === "dark");
  document.documentElement.dataset.theme = resolved;
}

interface ThemeState {
  preference: ThemePreference;
  resolved: ResolvedTheme;
  setPreference: (pref: ThemePreference) => void;
  syncSystem: () => void;
}

const initialPref = typeof window !== "undefined" ? readStoredTheme() : "system";

export const useThemeStore = create<ThemeState>((set, get) => ({
  preference: initialPref,
  resolved: resolveTheme(initialPref),
  setPreference: (preference) => {
    const resolved = resolveTheme(preference);
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, preference);
    } catch {
      // Ignore storage write errors.
    }
    applyThemeClass(resolved);
    set({ preference, resolved });
  },
  syncSystem: () => {
    const { preference } = get();
    if (preference !== "system") return;
    const resolved = resolveTheme("system");
    applyThemeClass(resolved);
    set({ resolved });
  },
}));
