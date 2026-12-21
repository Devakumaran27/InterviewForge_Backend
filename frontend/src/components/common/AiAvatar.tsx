import { Bot } from "lucide-react";
import { motion } from "motion/react";

interface AiAvatarProps {
  active?: boolean;
  label?: string;
  statusText?: string;
}

export function AiAvatar({ active = false, label = "AI Interviewer", statusText }: AiAvatarProps) {
  const subtitle = statusText ?? (active ? "Active adaptive session" : "Ready for next turn");
  return (
    <div className="flex items-center gap-3">
      <motion.div
        animate={active ? { scale: [1, 1.06, 1] } : { scale: 1 }}
        transition={{ duration: 2, repeat: active ? Infinity : 0 }}
        className="relative flex h-12 w-12 items-center justify-center rounded-2xl bg-gradient-to-br from-[var(--primary)] to-[var(--accent)] text-white shadow-md"
      >
        <Bot className="h-6 w-6" />
        {active && (
          <span
            aria-hidden="true"
            className="absolute -right-1 -top-1 h-3 w-3 rounded-full border-2 border-[var(--surface)] bg-[var(--success)]"
          />
        )}
      </motion.div>
      <div>
        <p className="text-sm font-semibold text-[var(--text-primary)]">{label}</p>
        <p className="text-xs text-[var(--text-secondary)]">{subtitle}</p>
      </div>
    </div>
  );
}
