import { cva, type VariantProps } from "class-variance-authority";
import type { HTMLAttributes } from "react";
import { cn } from "@/utils/cn";

const badgeVariants = cva(
  "inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-medium border",
  {
    variants: {
      tone: {
        neutral: "bg-[var(--surface-muted)] text-[var(--text-secondary)] border-[var(--border)]",
        primary: "bg-[var(--primary)]/10 text-[var(--primary)] border-[var(--primary)]/25",
        accent: "bg-[var(--accent)]/15 text-[var(--accent)] border-[var(--accent)]/30",
        success: "bg-emerald-500/10 text-[var(--success)] border-emerald-500/25",
        warning: "bg-amber-500/10 text-[var(--warning)] border-amber-500/25",
        error: "bg-red-500/10 text-[var(--error)] border-red-500/25",
      },
    },
    defaultVariants: { tone: "neutral" },
  }
);

export interface BadgeProps
  extends HTMLAttributes<HTMLSpanElement>, VariantProps<typeof badgeVariants> {}

export function Badge({ className, tone, ...props }: BadgeProps) {
  return <span className={cn(badgeVariants({ tone }), className)} {...props} />;
}
