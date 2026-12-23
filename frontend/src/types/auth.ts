export type OAuthStatus =
  | "disabled"
  | "initializing"
  | "unauthenticated"
  | "authenticating"
  | "verifying_identity"
  | "authenticated"
  | "error";

export interface OAuthIdentity {
  userId: string;
  email: string | null;
  emailVerified: boolean;
}

export interface VerifiedAuthUser {
  userId: string;
  email: string;
  emailVerified: boolean;
  role: string;
  authProvider: string;
}
