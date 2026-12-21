import { ChevronLeft, ChevronRight, Sparkles, X } from "lucide-react";
import { Link, NavLink } from "react-router-dom";
import { SIDEBAR_NAV_ITEMS } from "@/components/layout/navItems";
import { useSessionStore } from "@/stores/sessionStore";
import { cn } from "@/utils/cn";

interface SidebarProps {
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

function SidebarBrand({
  collapsed,
  onCloseMobile,
}: {
  collapsed: boolean;
  onCloseMobile: () => void;
}) {
  const toggleSidebar = useSessionStore((s) => s.toggleSidebar);
  return (
    <div className="flex h-16 items-center justify-between border-b border-white/15 px-4">
      <Link to="/" className="flex items-center gap-2.5 overflow-hidden" onClick={onCloseMobile}>
        <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-white/15">
          <Sparkles className="h-5 w-5 text-cyan-300" />
        </span>
        {!collapsed && <span className="truncate text-base font-bold">InterviewForge AI</span>}
      </Link>
      <button
        type="button"
        onClick={onCloseMobile}
        aria-label="Close navigation menu"
        className="rounded-lg p-1.5 hover:bg-white/15 lg:hidden"
      >
        <X className="h-5 w-5" />
      </button>
      <button
        type="button"
        onClick={toggleSidebar}
        aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
        className="hidden rounded-lg p-1.5 hover:bg-white/15 lg:inline-flex"
      >
        {collapsed ? <ChevronRight className="h-4 w-4" /> : <ChevronLeft className="h-4 w-4" />}
      </button>
    </div>
  );
}

export function Sidebar({ mobileOpen, onCloseMobile }: SidebarProps) {
  const collapsed = useSessionStore((s) => s.sidebarCollapsed);
  const interviewId = useSessionStore((s) => s.interviewId);

  return (
    <>
      {mobileOpen && (
        <div
          className="fixed inset-0 z-40 bg-slate-950/50 lg:hidden"
          onClick={onCloseMobile}
          aria-hidden="true"
        />
      )}
      <aside
        aria-label="Primary navigation"
        className={cn(
          "sidebar-gradient fixed inset-y-0 left-0 z-50 flex flex-col text-white shadow-xl transition-all duration-200 lg:static",
          collapsed ? "w-20" : "w-64",
          mobileOpen ? "translate-x-0" : "-translate-x-full lg:translate-x-0"
        )}
      >
        <SidebarBrand collapsed={collapsed} onCloseMobile={onCloseMobile} />
        <nav className="flex-1 space-y-1 overflow-y-auto px-3 py-4">
          {SIDEBAR_NAV_ITEMS.map(({ label, to, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              onClick={onCloseMobile}
              className={({ isActive }) =>
                cn(
                  "flex items-center gap-3 rounded-xl px-3 py-2.5 text-sm font-medium transition-colors",
                  isActive
                    ? "bg-white/20 text-white shadow-sm"
                    : "text-white/80 hover:bg-white/10 hover:text-white"
                )
              }
            >
              <Icon className="h-4 w-4 shrink-0" />
              {!collapsed && <span className="truncate">{label}</span>}
            </NavLink>
          ))}
        </nav>
        {!collapsed && (
          <div className="m-3 rounded-xl bg-white/10 p-3 text-xs text-white/85">
            <p className="font-semibold">Current Session</p>
            <p className="mt-0.5 truncate font-mono text-[11px] opacity-90">
              {interviewId ?? "No active session"}
            </p>
          </div>
        )}
      </aside>
    </>
  );
}
