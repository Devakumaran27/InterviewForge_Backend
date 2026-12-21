# InterviewForge AI Frontend — Technical Skills & Playbook

## Repository & Deployment Model

- **Single-Repository Architecture**: `frontend/` is part of the `InterviewForge_Backend` parent Git repository (`feature/*` branches → PR → squash merge to `main`), with `frontend/` as the frontend application and deployment root.
- **Separate Dependencies**: Python dependencies remain in `backend/requirements.txt`; React/Node dependencies remain in `backend/frontend/package.json` + `package-lock.json`.

## Stack & Conventions

- **Core**: React, TypeScript, Vite (`localhost:5173`, `strictPort: true`), Tailwind CSS, React Router, `@/` path alias.
- **UI**: shadcn/ui-style primitives (`class-variance-authority`, `clsx`, `tailwind-merge`), Lucide React, Motion (`motion/react`), Sonner, Recharts.
- **State & API**: TanStack Query (server state), Zustand (UI/session/theme/voice state), Axios (REST), React Hook Form + Zod (forms & env validation).
- **Mocks & Testing**: MSW (`msw/browser` + `msw/node`), Vitest, React Testing Library, Playwright, ESLint, Prettier.

## Backend Contract Alignment

- **REST**: `GET /`, `GET /health`, `GET /health/db`, `POST /interviews/{id}/start`, `POST /interviews/{id}/answer`, `GET /interviews/{id}`, `GET /interviews/{id}/report`, `GET /interviews/{id}/report/pdf`.
- **WebSocket**: `WS /interviews/{id}/voice` with first-frame `auth`, `start_recording`, `audio_chunk` / binary PCM16, `manual_complete`, `stop_recording`, `confirm_transcript`, `ping`.
- **Reports**: Distinguish `assessed === false || average_score === null` as `"Not assessed"`—never render as `0`. Hide unsupported per-round numeric score charts.
