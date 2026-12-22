export type OAuthStatus = "disabled" | "unauthenticated" | "authenticated";

export interface OAuthIdentity {
  userId: string;
  email: string | null;
  emailVerified: boolean;
}
