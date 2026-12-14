"""REST API endpoints for CS2 Intelligence Lab."""

from __future__ import annotations

import platform
import sys
from typing import Annotated

import numpy as np
import pandas as pd
import pyarrow as pa
import sklearn
from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from backend.app.core.constants import OFFICIAL_MODEL_ID
from backend.app.schemas.api import (
    DashboardOverviewResponse,
    ErrorBody,
    ErrorResponse,
    EvaluationModelsResponse,
    HealthModelStatus,
    HealthResponse,
    ModelEvaluationDetailResponse,
    ModelScoreSemantics,
    ModelsListResponse,
    ModelSummary,
    PredictResponse,
    ValidateWindowResponse,
)
from backend.app.services.evaluation_store import EvaluationStore
from backend.app.services.inference import run_window_prediction, validate_uploaded_window
from backend.app.services.model_registry import ModelRegistry
from src.features.stage03_window_features import (
    EXPECTED_ENGINEERED_FEATURES,
    EXPECTED_RAW_FEATURES,
    EXPECTED_TICKS,
    WindowValidationError,
)

router = APIRouter(prefix="/api", tags=["cs2-intelligence-lab"])


def _error_response(status_code: int, code: str, message: str, details: dict | None = None) -> JSONResponse:
    payload = ErrorResponse(
        error=ErrorBody(code=code, message=message, details=details or {})
    )
    return JSONResponse(status_code=status_code, content=payload.model_dump())


async def _read_upload_bounded(file: UploadFile, max_bytes: int) -> bytes:
    """Read an UploadFile incrementally and abort early if max_bytes is exceeded."""
    chunks: list[bytes] = []
    total = 0
    chunk_size = 262_144  # 256 KB
    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise WindowValidationError(
                code="FILE_TOO_LARGE",
                message=f"Uploaded file exceeds the maximum allowed size ({max_bytes:,} bytes).",
                details={"max_upload_bytes": max_bytes},
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _validation_error_status(code: str) -> int:
    if code == "FILE_TOO_LARGE":
        return 413
    if code == "UNSUPPORTED_FILE_FORMAT":
        return 415
    if code == "UNKNOWN_MODEL_ID":
        return 404
    return 422


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    settings = request.app.state.settings
    registry: ModelRegistry = request.app.state.model_registry
    loaded = [
        HealthModelStatus(
            model_id=m.model_id,
            display_name=m.display_name,
            role=m.role,  # type: ignore[arg-type]
            loaded=True,
            input_features=m.input_features,
            active_features=m.active_features,
            artifact_sha256_prefix=m.artifact_sha256_prefix,
        )
        for m in registry.list_models()
    ]
    return HealthResponse(
        status="ok" if registry.is_ready() else "degraded",
        service=settings.app_name,
        version=settings.app_version,
        official_model_id=OFFICIAL_MODEL_ID,
        stage03_pipeline_ready=True,
        raw_input_shape=(EXPECTED_TICKS, EXPECTED_RAW_FEATURES),
        engineered_feature_count=EXPECTED_ENGINEERED_FEATURES,
        max_upload_bytes=settings.max_upload_bytes,
        loaded_models=loaded,
        runtime={
            "python": sys.version.split()[0],
            "platform": platform.system(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyarrow": pa.__version__,
        },
    )


@router.get("/models", response_model=ModelsListResponse)
async def list_models(request: Request) -> ModelsListResponse:
    registry: ModelRegistry = request.app.state.model_registry
    models = [
        ModelSummary(
            model_id=m.model_id,
            display_name=m.display_name,
            algorithm=m.algorithm,
            configuration=m.configuration,
            role=m.role,  # type: ignore[arg-type]
            role_label=m.role_label,
            evaluation_governance=m.evaluation_governance,
            has_frozen_test_evaluation=m.has_frozen_test_evaluation,
            preprocessing=m.preprocessing,
            pipeline_steps=list(m.pipeline_steps),
            hyperparameters=m.hyperparameters,
            input_features=m.input_features,
            active_features=m.active_features,
            dropped_zero_variance_features=list(m.dropped_zero_variance_features),
            artifact_sha256_prefix=m.artifact_sha256_prefix,
            score_semantics=ModelScoreSemantics(
                score_type=m.score_type,  # type: ignore[arg-type]
                decision_threshold=m.decision_threshold,
                unit_label=m.score_unit_label,
                is_calibrated_probability=False,
                description=m.score_description,
            ),
        )
        for m in registry.list_models()
    ]
    return ModelsListResponse(official_model_id=OFFICIAL_MODEL_ID, models=models)


@router.get("/dashboard/overview", response_model=DashboardOverviewResponse)
async def dashboard_overview(request: Request) -> DashboardOverviewResponse:
    store: EvaluationStore = request.app.state.evaluation_store
    return store.get_dashboard_overview()


@router.get("/evaluation/models", response_model=EvaluationModelsResponse)
async def evaluation_models(request: Request) -> EvaluationModelsResponse:
    store: EvaluationStore = request.app.state.evaluation_store
    return store.get_evaluation_models()


@router.get("/evaluation/figures/{figure_id}")
async def evaluation_figure(figure_id: str, request: Request):
    store: EvaluationStore = request.app.state.evaluation_store
    path = store.resolve_figure_path(figure_id)
    if path is None:
        return _error_response(
            status_code=404,
            code="FIGURE_NOT_FOUND",
            message=f"Approved evaluation figure '{figure_id}' was not found.",
        )
    return FileResponse(
        path=path,
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@router.get("/evaluation/{model_id}", response_model=ModelEvaluationDetailResponse)
async def evaluation_model_detail(model_id: str, request: Request):
    store: EvaluationStore = request.app.state.evaluation_store
    detail = store.get_model_evaluation_detail(model_id)
    if detail is None:
        return _error_response(
            status_code=404,
            code="MODEL_EVALUATION_NOT_FOUND",
            message=f"No approved evaluation report exists for model '{model_id}'.",
        )
    return detail


@router.post("/validate-window", response_model=ValidateWindowResponse)
async def validate_window(
    request: Request,
    file: Annotated[UploadFile, File(description="Single 256x44 CS2CD Parquet context window")],
):
    settings = request.app.state.settings
    try:
        payload = await _read_upload_bounded(file, settings.max_upload_bytes)
        return validate_uploaded_window(
            filename=file.filename,
            payload=payload,
            max_upload_bytes=settings.max_upload_bytes,
        )
    except WindowValidationError as exc:
        return _error_response(
            status_code=_validation_error_status(exc.code),
            code=exc.code,
            message=exc.message,
            details=exc.details,
        )
    except Exception:
        return _error_response(
            status_code=500,
            code="VALIDATION_INTERNAL_ERROR",
            message="An unexpected error occurred while validating the uploaded Parquet window.",
        )


@router.post("/predict", response_model=PredictResponse)
async def predict_window(
    request: Request,
    file: Annotated[UploadFile, File(description="Single 256x44 CS2CD Parquet context window")],
    model_id: Annotated[str, Form(description="Target inference model ID")] = OFFICIAL_MODEL_ID,
):
    settings = request.app.state.settings
    registry: ModelRegistry = request.app.state.model_registry
    if not registry.is_ready():
        return _error_response(
            status_code=503,
            code="MODEL_NOT_READY",
            message="Approved machine learning models are not loaded on the server.",
        )

    try:
        payload = await _read_upload_bounded(file, settings.max_upload_bytes)
        return run_window_prediction(
            registry=registry,
            filename=file.filename,
            payload=payload,
            max_upload_bytes=settings.max_upload_bytes,
            model_id=model_id.strip() or OFFICIAL_MODEL_ID,
        )
    except WindowValidationError as exc:
        return _error_response(
            status_code=_validation_error_status(exc.code),
            code=exc.code,
            message=exc.message,
            details=exc.details,
        )
    except Exception:
        return _error_response(
            status_code=500,
            code="INFERENCE_INTERNAL_ERROR",
            message="An unexpected server error occurred during Stage 03 extraction or model inference.",
        )
