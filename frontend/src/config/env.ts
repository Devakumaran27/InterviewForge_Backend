import { z } from "zod";

const envSchema = z.object({
  VITE_API_BASE_URL: z.string().url().default("http://localhost:8000"),
  VITE_WS_BASE_URL: z
    .string()
    .refine((v) => v.startsWith("ws://") || v.startsWith("wss://"), {
      message: "VITE_WS_BASE_URL must start with ws:// or wss://",
    })
    .default("ws://localhost:8000"),
  VITE_ENABLE_MOCKS: z
    .enum(["true", "false"])
    .optional()
    .transform((v) => (v !== undefined ? v === "true" : import.meta.env.DEV)),
  VITE_ENABLE_OAUTH: z
    .enum(["true", "false"])
    .optional()
    .transform((v) => v === "true"),
  VITE_SUPABASE_URL: z.string().url().optional(),
  VITE_SUPABASE_ANON_KEY: z.string().min(10).optional(),
});

export type AppEnv = z.infer<typeof envSchema>;

export function parseEnv(raw: Record<string, unknown> = import.meta.env): AppEnv {
  return envSchema.parse({
    VITE_API_BASE_URL: raw.VITE_API_BASE_URL || undefined,
    VITE_WS_BASE_URL: raw.VITE_WS_BASE_URL || undefined,
    VITE_ENABLE_MOCKS: raw.VITE_ENABLE_MOCKS || undefined,
    VITE_ENABLE_OAUTH: raw.VITE_ENABLE_OAUTH || undefined,
    VITE_SUPABASE_URL: raw.VITE_SUPABASE_URL || undefined,
    VITE_SUPABASE_ANON_KEY: raw.VITE_SUPABASE_ANON_KEY || undefined,
  });
}

export const appEnv: AppEnv = parseEnv();
