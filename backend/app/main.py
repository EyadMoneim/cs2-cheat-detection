"""FastAPI application entry point for CS2 Intelligence Lab."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.routes import router as api_router
from backend.app.core.config import Settings, get_settings
from backend.app.schemas.api import ErrorBody, ErrorResponse
from backend.app.services.evaluation_store import EvaluationStore
from backend.app.services.model_registry import ModelRegistry


def create_app(settings: Settings | None = None) -> FastAPI:
    """Application factory enabling clean configuration overrides in tests."""
    resolved_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        registry = ModelRegistry(resolved_settings)
        registry.load_all()
        evaluation_store = EvaluationStore(resolved_settings)
        evaluation_store.load_all()

        app.state.settings = resolved_settings
        app.state.model_registry = registry
        app.state.evaluation_store = evaluation_store
        yield

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        description=(
            "Academic demonstration REST API for CS2 Cheat Detection using the approved "
            "Stage 03 feature-engineering pipeline and frozen scikit-learn models."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(resolved_settings.cors_origins),
        allow_origin_regex=resolved_settings.cors_origin_regex,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, _exc: Exception) -> JSONResponse:
        # Never expose internal stack traces or filesystem paths to clients
        body = ErrorResponse(
            error=ErrorBody(
                code="INTERNAL_SERVER_ERROR",
                message="An unexpected internal server error occurred.",
            )
        )
        return JSONResponse(status_code=500, content=body.model_dump())

    @app.get("/", include_in_schema=False)
    async def root() -> dict[str, str]:
        return {
            "service": resolved_settings.app_name,
            "version": resolved_settings.app_version,
            "health": "/api/health",
        }

    app.include_router(api_router)
    return app


app = create_app()
