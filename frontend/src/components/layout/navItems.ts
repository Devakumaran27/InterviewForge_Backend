import {
  BarChart3,
  BookOpen,
  FileText,
  KeyRound,
  LayoutDashboard,
  Mic,
  PlusCircle,
  Settings,
  type LucideIcon,
} from "lucide-react";

export interface NavItem {
  label: string;
  to: string;
  icon: LucideIcon;
}

export const SIDEBAR_NAV_ITEMS: NavItem[] = [
  { label: "Command Center", to: "/dashboard", icon: LayoutDashboard },
  { label: "Interview Access", to: "/access", icon: KeyRound },
  { label: "New Interview", to: "/new-interview", icon: PlusCircle },
  { label: "Current Interview", to: "/lobby", icon: Mic },
  { label: "Assessment", to: "/assessment", icon: BarChart3 },
  { label: "Reports", to: "/reports", icon: FileText },
  { label: "AI Coaching", to: "/recommendations", icon: BookOpen },
  { label: "Settings", to: "/settings", icon: Settings },
];
