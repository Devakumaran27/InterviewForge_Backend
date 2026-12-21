# InterviewForge AI Frontend — Agent Instructions

## Mission & Architecture

- Build the React + TypeScript + Vite frontend for InterviewForge AI inside `backend/frontend/`.
- Both the Python backend and React frontend live in the **same parent Git repository** (`InterviewForge_Backend`), while maintaining separate dependencies (`requirements.txt` vs `frontend/package.json`) and separate deployment roots (`frontend/` for frontend deployment).
- All frontend and backend changes use the existing feature-branch and pull-request workflow targeting `main`.
- Preserve all backend contracts (`REST` + `WS /interviews/{interview_id}/voice`) without duplicating backend AI scoring, rubric logic, or credential handling.
- Keep `VITE_ENABLE_MOCKS=true` visibly labeled as Demo / Offline Mode; never fall back silently from live mode to synthetic data.

## Mandatory Engineering Rules

1. **Strict TypeScript**: `strict: true`, no unapproved `any`, explicit discriminated unions and Zod runtime validation at boundaries.
2. **Function Length**: Target 30–60 physical lines per repository-owned function/component/hook/test; hard maximum 60 lines (excluding generated `src/components/ui/` primitives).
3. **Security**: Never store candidate bearer tokens in `localStorage`, `sessionStorage`, URL query params, or logs. Never expose backend keys (`X-API-Key`, Gemini, Supabase, DB URLs).
4. **Three-Test Strategy**: Add exactly 3 focused tests per feature batch.
5. **Cleanup**: Clean up timers, `AudioContext`, `MediaStream`, and `WebSocket` listeners on unmount.
6. **Git**: Keep `frontend/.env` untracked, `frontend/.env.example` placeholder-only, and obtain owner approval before committing or pushing.
