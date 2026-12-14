"""Online inference service wrapping exact Stage 03 extraction and fitted pipelines."""

from __future__ import annotations

import time
from pathlib import Path

from backend.app.core.constants import OFFICIAL_MODEL_ID, STANDARD_LIMITATIONS
from backend.app.schemas.api import (
    ModelProvenance,
    PredictionScore,
    PredictResponse,
    ValidateWindowResponse,
    WindowTelemetrySummary,
)
from backend.app.services.model_registry import LoadedModel, ModelRegistry
from src.features.stage03_window_features import (
    WindowValidationError,
    validate_and_extract_parquet_bytes,
)


def _sanitize_filename(raw_name: str | None) -> str:
    if not raw_name:
        return "uploaded_window.parquet"
    # Strip directory components so paths are never echoed back
    return Path(raw_name).name[:180]


def _check_upload_basics(filename: str, payload: bytes, max_upload_bytes: int) -> None:
    if not filename.lower().endswith(".parquet"):
        raise WindowValidationError(
            code="UNSUPPORTED_FILE_FORMAT",
            message="Unsupported file format. Upload a single original .parquet context-window file.",
            details={"expected_extension": ".parquet"},
        )
    if len(payload) == 0:
        raise WindowValidationError(
            code="EMPTY_FILE",
            message="Uploaded Parquet file is empty (0 bytes).",
        )
    if len(payload) > max_upload_bytes:
        raise WindowValidationError(
            code="FILE_TOO_LARGE",
            message=(
                f"Uploaded file ({len(payload):,} bytes) exceeds the maximum allowed size "
                f"({max_upload_bytes:,} bytes)."
            ),
            details={"file_size_bytes": len(payload), "max_upload_bytes": max_upload_bytes},
        )


def validate_uploaded_window(
    *,
    filename: str | None,
    payload: bytes,
    max_upload_bytes: int,
) -> ValidateWindowResponse:
    """Validate an uploaded raw Parquet window without executing model inference."""
    safe_name = _sanitize_filename(filename)
    _check_upload_basics(safe_name, payload, max_upload_bytes)
    validated = validate_and_extract_parquet_bytes(payload)

    return ValidateWindowResponse(
        valid=True,
        filename=safe_name,
        file_size_bytes=len(payload),
        checks_passed=[
            "Valid Apache Parquet binary structure",
            "Exact shape: 256 ticks x 44 raw features",
            "Exact Stage 03 column names and ordering",
            "All 44 raw columns verified float32",
            "Zero null, NaN, +inf, or -inf values",
            "Binary indicators in {0.0, 1.0} and map indicators constant across all 256 ticks",
            "Stage 03 aggregation produced 233 finite float32 engineered features",
        ],
        window_summary=WindowTelemetrySummary(**validated.telemetry_summary),
        message="Context window passed all Stage 03 schema, type, finiteness, and structural checks.",
    )


def run_window_prediction(
    *,
    registry: ModelRegistry,
    filename: str | None,
    payload: bytes,
    max_upload_bytes: int,
    model_id: str = OFFICIAL_MODEL_ID,
) -> PredictResponse:
    """Run exact Stage 03 feature extraction and inference on a single uploaded Parquet window."""
    safe_name = _sanitize_filename(filename)
    _check_upload_basics(safe_name, payload, max_upload_bytes)

    loaded: LoadedModel | None = registry.get(model_id)
    if loaded is None:
        raise WindowValidationError(
            code="UNKNOWN_MODEL_ID",
            message=f"Model '{model_id}' is not available for inference.",
            details={"available_model_ids": [m.model_id for m in registry.list_models()]},
        )

    t0 = time.perf_counter()
    validated = validate_and_extract_parquet_bytes(payload)

    # Confirm exact feature-schema match with the fitted pipeline before calling predict
    expected_names = getattr(loaded.pipeline, "feature_names_in_", None)
    if expected_names is not None and list(validated.feature_frame.columns) != list(expected_names):
        raise WindowValidationError(
            code="FEATURE_SCHEMA_MISMATCH",
            message="Engineered feature schema does not match the loaded model pipeline.",
        )

    pred_int = int(loaded.pipeline.predict(validated.feature_frame)[0])
    if pred_int not in (0, 1):
        raise RuntimeError(f"Unexpected class label returned by pipeline: {pred_int}")

    if loaded.score_type == "decision_function":
        score_value = float(loaded.pipeline.decision_function(validated.feature_frame)[0])
        if score_value >= loaded.decision_threshold:
            interpretation = (
                f"Signed margin of {score_value:+.4f} lies above the 0.00 decision hyperplane "
                "(class 1 side). Larger positive magnitudes indicate greater distance from the "
                "boundary, not a calibrated probability."
            )
        else:
            interpretation = (
                f"Signed margin of {score_value:+.4f} lies below the 0.00 decision hyperplane "
                "(class 0 side). More negative magnitudes indicate greater distance from the "
                "boundary, not a calibrated probability."
            )
    else:
        score_value = float(loaded.pipeline.predict_proba(validated.feature_frame)[0, 1])
        interpretation = (
            f"Uncalibrated tree-ensemble vote fraction of {score_value:.4f} "
            f"({'above' if score_value >= loaded.decision_threshold else 'below'} the 0.50 "
            "decision threshold across 300 trees). Formal probability calibration was not fitted."
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    predicted_label = "cheater" if pred_int == 1 else "not_cheater"

    if pred_int == 1:
        window_assessment = (
            "The supplied 256-tick context window exhibits feature patterns associated with the "
            "positive class ('cheater') in the weakly labeled CS2CD training distribution. "
            "This is a window-level statistical prediction, not proof of cheating."
        )
    else:
        window_assessment = (
            "The supplied 256-tick context window aligns with the negative class ('not_cheater') "
            "in the CS2CD training distribution. Because labels are player-level and models have "
            "non-zero false negative rates, this applies strictly to this window."
        )

    return PredictResponse(
        filename=safe_name,
        file_size_bytes=len(payload),
        prediction=pred_int,  # type: ignore[arg-type]
        predicted_label=predicted_label,  # type: ignore[arg-type]
        window_assessment=window_assessment,
        score=PredictionScore(
            value=round(score_value, 6),
            score_type=loaded.score_type,  # type: ignore[arg-type]
            decision_threshold=loaded.decision_threshold,
            unit_label=loaded.score_unit_label,
            is_calibrated_probability=False,
            interpretation=interpretation,
        ),
        model_provenance=ModelProvenance(
            model_id=loaded.model_id,
            display_name=loaded.display_name,
            role=loaded.role,  # type: ignore[arg-type]
            role_label=loaded.role_label,
            evaluation_governance=loaded.evaluation_governance,
            pipeline_steps=list(loaded.pipeline_steps),
            preprocessing=loaded.preprocessing,
            input_features=loaded.input_features,
            active_features=loaded.active_features,
            artifact_sha256_prefix=loaded.artifact_sha256_prefix,
        ),
        window_summary=WindowTelemetrySummary(**validated.telemetry_summary),
        inference_time_ms=elapsed_ms,
        limitations=list(STANDARD_LIMITATIONS),
    )
