"""FastAPI application exposing POST /v1/systemone."""
from contextlib import asynccontextmanager
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException

from schemas import SystemOneRequest, SystemOneResponse
from service import DeciderScorer, run_systemone


def create_app(scorer: DeciderScorer | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.scorer is None:
            checkpoint = os.environ.get("DECIDER_CHECKPOINT")
            if not checkpoint:
                raise RuntimeError(
                    "Set DECIDER_CHECKPOINT environment variable or pass scorer to create_app()."
                )
            dequantize = os.environ.get("DECIDER_DEQUANTIZE", "0") == "1"
            from model_adapter import DeciderCheckpointScorer

            app.state.scorer = DeciderCheckpointScorer(Path(checkpoint), dequantize=dequantize)
        yield

    app = FastAPI(title="Bank Decider SystemOne API", version="1.0.0", lifespan=lifespan)
    app.state.scorer = scorer

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/systemone", response_model=SystemOneResponse)
    def systemone(request: SystemOneRequest) -> SystemOneResponse:
        active_scorer: DeciderScorer | None = app.state.scorer
        if active_scorer is None:
            raise HTTPException(status_code=503, detail="Model scorer is not initialized.")
        return run_systemone(request, active_scorer)

    return app


app = create_app()
