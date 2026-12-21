import { z } from "zod";

export const sessionAccessSchema = z.object({
  interviewId: z
    .string()
    .trim()
    .min(4, "Interview ID must be at least 4 characters.")
    .max(128, "Interview ID is too long.")
    .regex(/^[A-Za-z0-9_-]+$/, "Use letters, numbers, hyphens, or underscores only."),
  accessToken: z
    .string()
    .trim()
    .min(8, "Candidate bearer token is required.")
    .max(2048, "Token exceeds maximum length."),
});

export type SessionAccessFormValues = z.infer<typeof sessionAccessSchema>;

export const textAnswerSchema = z.object({
  candidateAnswer: z
    .string()
    .trim()
    .min(1, "Please enter your answer before submitting.")
    .max(12000, "Answer cannot exceed 12,000 characters."),
});

export type TextAnswerFormValues = z.infer<typeof textAnswerSchema>;
