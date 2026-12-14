"""Safe one-time loader and cache for approved scikit-learn model pipelines."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
from sklearn.pipeline import Pipeline

from backend.app.core.config import Settings
from backend.app.core.constants import BONUS_MODEL_ID, OFFICIAL_MODEL_ID
from src.features.stage03_window_features import (
    ENGINEERED_FEATURE_COLUMNS,
    EXPECTED_ENGINEERED_FEATURES,
)


class ModelRegistryError(RuntimeError):
    """Raised when an approved model artifact cannot be loaded or verified."""


@dataclass(frozen=True)
class LoadedModel:
    """In-memory fitted scikit-learn pipeline and verified provenance metadata."""

    model_id: str
    display_name: str
    algorithm: str
    configuration: str
    role: str  # "official" | "bonus"
    role_label: str
    evaluation_governance: str
    has_frozen_test_evaluation: bool
    preprocessing: str
    pipeline_steps: tuple[str, ...]
    hyperparameters: dict[str, Any]
    input_features: int
    active_features: int
    dropped_zero_variance_features: tuple[str, ...]
    artifact_sha256: str
    score_type: str  # "decision_function" | "predict_proba"
    decision_threshold: float
    score_unit_label: str
    score_description: str
    pipeline: Pipeline

    @property
    def artifact_sha256_prefix(self) -> str:
        return self.artifact_sha256[:12]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65_536), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ModelRegistry:
    """Loads approved model artifacts once at startup and verifies schema integrity."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._models: dict[str, LoadedModel] = {}

    def load_all(self) -> None:
        """Load and verify the official RBF SVM and bonus Random Forest pipelines."""
        stage05_meta = json.loads(
            (self._settings.metrics_dir / "stage05" / "stage05_test_metrics.json").read_text(
                encoding="utf-8"
            )
        )
        rf_meta = json.loads(
            (self._settings.metrics_dir / "stage04" / "random_forest_validation_metrics.json").read_text(
                encoding="utf-8"
            )
        )

        # 1. Official RBF SVM pipeline
        svm_sel = stage05_meta["selected_model"]
        svm_path = self._settings.models_dir / "svm_rbf_pipeline.joblib"
        svm_loaded = self._load_and_verify_pipeline(
            model_id=OFFICIAL_MODEL_ID,
            artifact_path=svm_path,
            expected_sha256=svm_sel.get("artifact_sha256"),
            display_name="RBF SVM (Official Final Model)",
            algorithm=svm_sel["algorithm"],
            configuration=svm_sel["configuration"],
            role="official",
            role_label="Official Final Model (Stage 05 Test-Evaluated)",
            evaluation_governance=(
                "Selected via Stage 04 validation ranking and frozen for single-pass Stage 05 "
                "test evaluation (4,754 windows across 48 match groups)."
            ),
            has_frozen_test_evaluation=True,
            preprocessing=svm_sel["preprocessing"],
            hyperparameters=svm_sel["hyperparameters"],
            dropped_features=tuple(svm_sel["dropped_zero_variance_features"]),
            score_type="decision_function",
            decision_threshold=0.0,
            score_unit_label="Signed margin (decision_function)",
            score_description=(
                "Unbounded signed distance to the RBF SVM hyperplane (boundary = 0.0). "
                "Positive values map to 'cheater' and negative values map to 'not_cheater'. "
                "This margin is NOT a calibrated probability."
            ),
        )

        # 2. Bonus Random Forest pipeline
        rf_sel = rf_meta["selected_model"]
        rf_path = self._settings.models_dir / "random_forest_pipeline.joblib"
        rf_loaded = self._load_and_verify_pipeline(
            model_id=BONUS_MODEL_ID,
            artifact_path=rf_path,
            expected_sha256=rf_sel.get("artifact_sha256"),
            display_name="Random Forest (Bonus Ensemble)",
            algorithm="Random Forest",
            configuration="RandomForestClassifier (300 trees, Bonus)",
            role="bonus",
            role_label="Bonus Upgraded Tree Ensemble (Validation-Only)",
            evaluation_governance=(
                "Trained on the train split and evaluated strictly on Stage 04F validation "
                "(4,667 windows across 48 match groups). Deliberately NOT evaluated on the test split."
            ),
            has_frozen_test_evaluation=False,
            preprocessing=rf_sel["preprocessing"],
            hyperparameters=rf_meta["hyperparameter_tuning"]["best_params"],
            dropped_features=tuple(rf_meta["dataset"]["dropped_zero_variance_features"]),
            score_type="predict_proba",
            decision_threshold=0.5,
            score_unit_label="Uncalibrated tree-ensemble vote fraction",
            score_description=(
                "Proportion of class-weighted votes for class 1 ('cheater') across 300 trees "
                "(threshold = 0.50). Formal probability calibration was not performed; treat as "
                "an uncalibrated ranking score."
            ),
        )

        self._models = {
            OFFICIAL_MODEL_ID: svm_loaded,
            BONUS_MODEL_ID: rf_loaded,
        }

    def _load_and_verify_pipeline(
        self,
        *,
        model_id: str,
        artifact_path: Path,
        expected_sha256: str | None,
        display_name: str,
        algorithm: str,
        configuration: str,
        role: str,
        role_label: str,
        evaluation_governance: str,
        has_frozen_test_evaluation: bool,
        preprocessing: str,
        hyperparameters: dict[str, Any],
        dropped_features: tuple[str, ...],
        score_type: str,
        decision_threshold: float,
        score_unit_label: str,
        score_description: str,
    ) -> LoadedModel:
        if not artifact_path.is_file():
            raise ModelRegistryError(f"Required model artifact missing for '{model_id}'.")

        actual_sha256 = _sha256_file(artifact_path)
        if expected_sha256 and actual_sha256 != expected_sha256:
            raise ModelRegistryError(
                f"SHA-256 verification failed for model '{model_id}'."
            )

        try:
            pipeline = joblib.load(artifact_path)
        except Exception as exc:
            raise ModelRegistryError(
                f"Failed to deserialize model artifact for '{model_id}': {type(exc).__name__}"
            ) from exc

        if not isinstance(pipeline, Pipeline):
            raise ModelRegistryError(f"Loaded artifact for '{model_id}' is not an sklearn Pipeline.")

        n_features_in = int(getattr(pipeline, "n_features_in_", -1))
        if n_features_in != EXPECTED_ENGINEERED_FEATURES:
            raise ModelRegistryError(
                f"Model '{model_id}' expects {n_features_in} features, expected {EXPECTED_ENGINEERED_FEATURES}."
            )

        feature_names_in = getattr(pipeline, "feature_names_in_", None)
        if feature_names_in is not None and list(feature_names_in) != list(ENGINEERED_FEATURE_COLUMNS):
            raise ModelRegistryError(
                f"Model '{model_id}' feature_names_in_ does not match Stage 03 feature order."
            )

        vt = pipeline.named_steps.get("vt")
        if vt is not None and hasattr(vt, "get_support"):
            active_features = int(vt.get_support().sum())
        else:
            active_features = n_features_in

        if score_type == "decision_function" and not hasattr(pipeline, "decision_function"):
            raise ModelRegistryError(f"Model '{model_id}' does not expose decision_function.")
        if score_type == "predict_proba" and not hasattr(pipeline, "predict_proba"):
            raise ModelRegistryError(f"Model '{model_id}' does not expose predict_proba.")

        return LoadedModel(
            model_id=model_id,
            display_name=display_name,
            algorithm=algorithm,
            configuration=configuration,
            role=role,
            role_label=role_label,
            evaluation_governance=evaluation_governance,
            has_frozen_test_evaluation=has_frozen_test_evaluation,
            preprocessing=preprocessing,
            pipeline_steps=tuple(name for name, _ in pipeline.steps),
            hyperparameters=hyperparameters,
            input_features=n_features_in,
            active_features=active_features,
            dropped_zero_variance_features=dropped_features,
            artifact_sha256=actual_sha256,
            score_type=score_type,
            decision_threshold=decision_threshold,
            score_unit_label=score_unit_label,
            score_description=score_description,
            pipeline=pipeline,
        )

    def get(self, model_id: str) -> LoadedModel | None:
        return self._models.get(model_id)

    def list_models(self) -> list[LoadedModel]:
        return list(self._models.values())

    def is_ready(self) -> bool:
        return OFFICIAL_MODEL_ID in self._models
