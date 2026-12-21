import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterAll, afterEach, beforeAll } from "vitest";
import { resetMockInterviewState } from "@/mocks/mockInterviewState";
import { server } from "@/mocks/server";
import { useSessionStore } from "@/stores/sessionStore";

class ResizeObserverStub {
  observe() {}
  unobserve() {}
  disconnect() {}
}

if (typeof window !== "undefined" && !window.ResizeObserver) {
  window.ResizeObserver = ResizeObserverStub;
}

beforeAll(() => server.listen({ onUnhandledRequest: "error" }));
afterEach(() => {
  server.resetHandlers();
  resetMockInterviewState();
  useSessionStore.getState().clearSession();
  useSessionStore.getState().setMockScenario("in_progress");
  cleanup();
});
afterAll(() => server.close());
