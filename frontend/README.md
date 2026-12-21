# InterviewForge AI — Frontend (`frontend/`)

React + TypeScript + Vite frontend for **InterviewForge AI**, maintained inside the `InterviewForge_Backend` parent Git repository with `frontend/` as its independent dependency and deployment root.

## Architecture

- **Parent Git Repository**: `InterviewForge_Backend` (shared feature-branch and PR workflow).
- **Separate Dependencies**: Managed via `frontend/package.json` and `frontend/package-lock.json`.
- **Development URL**: `http://localhost:5173` (`strictPort: true`, matching backend `INTERVIEW_CORS_ORIGINS`).

## Scripts

```bash
npm run dev          # Start Vite dev server on http://localhost:5173
npm run typecheck    # TypeScript strict check
npm run lint         # ESLint check
npm run format:check # Prettier check
npm run test:run     # Vitest + RTL + MSW unit/integration tests
npm run build        # Production build (dist/)
```
