import { BrowserRouter, Route, Routes } from "react-router-dom";
import { AuthCallbackPage } from "@/pages/AuthCallbackPage";
import { AssessmentDashboardPage } from "@/pages/AssessmentDashboardPage";
import { CommandCenterPage } from "@/pages/CommandCenterPage";
import { InterviewLobbyPage } from "@/pages/InterviewLobbyPage";
import { LandingPage } from "@/pages/LandingPage";
import { LiveInterviewPage } from "@/pages/LiveInterviewPage";
import { LoginPage } from "@/pages/LoginPage";
import { NewInterviewPage } from "@/pages/NewInterviewPage";
import { NotFoundPage } from "@/pages/NotFoundPage";
import { RecommendationsPage } from "@/pages/RecommendationsPage";
import { ReportsPage } from "@/pages/ReportsPage";
import { SessionAccessPage } from "@/pages/SessionAccessPage";
import { SettingsPage } from "@/pages/SettingsPage";

export function AppRoutes() {
  return (
    <Routes>
      <Route path="/" element={<LandingPage />} />
      <Route path="/login" element={<LoginPage />} />
      <Route path="/auth/callback" element={<AuthCallbackPage />} />
      <Route path="/access" element={<SessionAccessPage />} />
      <Route path="/new-interview" element={<NewInterviewPage />} />
      <Route path="/dashboard" element={<CommandCenterPage />} />
      <Route path="/lobby" element={<InterviewLobbyPage />} />
      <Route path="/interview" element={<LiveInterviewPage />} />
      <Route path="/assessment" element={<AssessmentDashboardPage />} />
      <Route path="/reports" element={<ReportsPage />} />
      <Route path="/recommendations" element={<RecommendationsPage />} />
      <Route path="/settings" element={<SettingsPage />} />
      <Route path="*" element={<NotFoundPage />} />
    </Routes>
  );
}

export function AppRouter() {
  return (
    <BrowserRouter>
      <AppRoutes />
    </BrowserRouter>
  );
}
