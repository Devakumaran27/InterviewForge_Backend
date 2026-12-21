import { BarChart3, Home, Mic, Settings } from "lucide-react";
import { NavLink } from "react-router-dom";
import { cn } from "@/utils/cn";

const MOBILE_NAV = [
  { label: "Home", to: "/dashboard", icon: Home },
  { label: "Interview", to: "/lobby", icon: Mic },
  { label: "Reports", to: "/assessment", icon: BarChart3 },
  { label: "Settings", to: "/settings", icon: Settings },
];

export function MobileBottomNav() {
  return (
    <nav
      aria-label="Mobile bottom navigation"
      className="glass-card fixed inset-x-0 bottom-0 z-40 border-t border-[var(--border)] px-2 pb-[env(safe-area-inset-bottom)] lg:hidden"
    >
      <div className="grid grid-cols-4 gap-1 py-1">
        {MOBILE_NAV.map(({ label, to, icon: Icon }) => (
          <NavLink
            key={to}
            to={to}
            className={({ isActive }) =>
              cn(
                "flex min-h-[44px] min-w-[44px] flex-col items-center justify-center gap-0.5 rounded-xl px-2 py-1 text-[11px] font-medium transition-colors",
                isActive
                  ? "bg-[var(--primary)]/15 text-[var(--primary)]"
                  : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              )
            }
          >
            <Icon className="h-4 w-4" />
            <span>{label}</span>
          </NavLink>
        ))}
      </div>
    </nav>
  );
}
