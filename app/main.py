from fastapi import FastAPI

app = FastAPI(
    title="InterviewForge AI",
    version="1.0.0",
    description="RAG-Enhanced Agentic Adaptive Interview Simulator.",
)


@app.get("/", response_model=dict[str, str])
async def root() -> dict[str, str]:
    """Verify that the backend application is running."""
    return {
        "project": "InterviewForge AI",
        "version": "1.0.0",
        "status": "running",
    }


@app.get("/health", response_model=dict[str, str])
async def health_check() -> dict[str, str]:
    """Verify application availability."""
    return {
        "status": "healthy",
        "service": "InterviewForge Backend",
    }
