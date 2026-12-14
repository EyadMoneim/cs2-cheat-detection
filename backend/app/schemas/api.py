"""Pydantic API schemas for CS2 Intelligence Lab."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ErrorBody(BaseModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    error: ErrorBody


class HealthModelStatus(BaseModel):
    model_id: str
    display_name: str
    role: Literal["official", "bonus"]
    loaded: bool
    input_features: int
    active_features: int
    artifact_sha256_prefix: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    version: str
    official_model_id: str
    stage03_pipeline_ready: bool
    raw_input_shape: tuple[int, int]
    engineered_feature_count: int
    max_upload_bytes: int
    loaded_models: list[HealthModelStatus]
    runtime: dict[str, str]


class ModelScoreSemantics(BaseModel):
    score_type: Literal["decision_function", "predict_proba"]
    decision_threshold: float
    unit_label: str
    is_calibrated_probability: bool
    description: str


class ModelSummary(BaseModel):
    model_id: str
    display_name: str
    algorithm: str
    configuration: str
    role: Literal["official", "bonus"]
    role_label: str
    evaluation_governance: str
    has_frozen_test_evaluation: bool
    preprocessing: str
    pipeline_steps: list[str]
    hyperparameters: dict[str, Any]
    input_features: int
    active_features: int
    dropped_zero_variance_features: list[str]
    artifact_sha256_prefix: str
    score_semantics: ModelScoreSemantics


class ModelsListResponse(BaseModel):
    official_model_id: str
    models: list[ModelSummary]


class SplitOverview(BaseModel):
    split: Literal["train", "val", "test"]
    label: str
    samples: int
    groups: int
    cheater_count: int
    not_cheater_count: int
    cheater_ratio: float
    purpose: str


class ConfusionMatrixData(BaseModel):
    tn: int
    fp: int
    fn: int
    tp: int
    total: int


class EvaluationMetrics(BaseModel):
    average_precision: float
    roc_auc: float
    accuracy: float
    balanced_accuracy: float
    precision: float
    recall: float
    f1: float
    specificity: float
    false_positive_rate: float | None = None
    false_negative_rate: float | None = None
    negative_predictive_value: float | None = None
    inference_time_sec: float | None = None


class ModelComparisonRow(BaseModel):
    rank_val_ap: int
    model_id: str
    algorithm: str
    configuration: str
    display_name: str
    role: str
    is_official: bool
    is_bonus: bool
    has_frozen_test_evaluation: bool
    preprocessing: str
    best_hyperparameters: str
    score_type: str
    cv_ap_mean: float
    cv_ap_std: float
    validation_metrics: EvaluationMetrics
    validation_confusion_matrix: ConfusionMatrixData
    final_fit_time_sec: float
    cv_search_time_sec: float


class DashboardOverviewResponse(BaseModel):
    project_title: str
    project_subtitle: str
    official_model_id: str
    official_model_name: str
    bonus_model_id: str
    bonus_model_name: str
    dataset: dict[str, Any]
    splits: list[SplitOverview]
    feature_pipeline: dict[str, Any]
    official_test_summary: dict[str, Any]
    official_validation_summary: dict[str, Any]
    bonus_validation_summary: dict[str, Any]
    model_highlights: list[ModelComparisonRow]
    academic_context: list[str]


class ClassImbalanceComparisonItem(BaseModel):
    model: str
    class_weight: str
    best_params: str
    cv_ap: float
    val_accuracy: float
    val_precision: float
    val_recall: float
    val_f1: float
    val_balanced_accuracy: float
    val_roc_auc: float
    val_ap: float


class EvaluationModelsResponse(BaseModel):
    official_model_id: str
    bonus_model_id: str
    validation_split_summary: dict[str, Any]
    test_split_summary: dict[str, Any]
    governance_notes: list[str]
    models: list[ModelComparisonRow]
    official_test_metrics: EvaluationMetrics
    official_test_confusion_matrix: ConfusionMatrixData
    class_imbalance_comparison: list[ClassImbalanceComparisonItem]


class FigureReference(BaseModel):
    figure_id: str
    title: str
    split: str
    caption: str
    url: str


class DecisionScoreSubset(BaseModel):
    subset: str
    n: int
    mean: float
    std: float
    min: float
    p25: float
    median: float
    p75: float
    max: float
    pct_within_abs_0_5: float


class GroupErrorRecord(BaseModel):
    group_id: str
    match_id: str
    n_windows: int
    n_players: int
    n_cheater: int
    n_not_cheater: int
    cheater_prevalence: float
    tp: int
    tn: int
    fp: int
    fn: int
    total_errors: int
    error_rate: float
    accuracy: float
    fpr: float | None = None
    fnr: float | None = None
    share_of_all_test_errors_pct: float


class FeatureImportanceEntry(BaseModel):
    rank: int
    feature: str
    importance_mean: float
    importance_std: float
    cumulative_importance: float


class FrozenTestEvaluationDetail(BaseModel):
    split: Literal["test"] = "test"
    samples: int
    groups: int
    cheater_count: int
    not_cheater_count: int
    positive_prevalence: float
    protocol: dict[str, Any]
    metrics: EvaluationMetrics
    confusion_matrix: ConfusionMatrixData
    classwise_metrics: dict[str, Any]
    decision_score_summary: list[DecisionScoreSubset]
    group_error_summary: dict[str, Any]
    group_errors: list[GroupErrorRecord]


class ModelEvaluationDetailResponse(BaseModel):
    model_id: str
    display_name: str
    algorithm: str
    configuration: str
    role: str
    is_official: bool
    is_bonus: bool
    preprocessing: str
    best_hyperparameters: str
    score_type: str
    cv_ap_mean: float
    cv_ap_std: float
    validation_samples: int
    validation_groups: int
    validation_metrics: EvaluationMetrics
    validation_confusion_matrix: ConfusionMatrixData
    test_evaluation: FrozenTestEvaluationDetail | None
    test_evaluation_note: str
    feature_importance: list[FeatureImportanceEntry] | None
    feature_importance_note: str
    figures: list[FigureReference]


class WindowTelemetrySummary(BaseModel):
    ticks: int
    raw_features: int
    engineered_features: int
    detected_map: str
    primary_weapon: str
    shots_fired: int
    kills_in_window: int
    headshot_kill: bool
    wallbang_kill: bool
    smoke_kill: bool
    mean_attacker_vel: float
    max_yaw_delta: float


class ValidateWindowResponse(BaseModel):
    valid: bool
    filename: str
    file_size_bytes: int
    checks_passed: list[str]
    window_summary: WindowTelemetrySummary
    message: str


class PredictionScore(BaseModel):
    value: float
    score_type: Literal["decision_function", "predict_proba"]
    decision_threshold: float
    unit_label: str
    is_calibrated_probability: bool
    interpretation: str


class ModelProvenance(BaseModel):
    model_id: str
    display_name: str
    role: Literal["official", "bonus"]
    role_label: str
    evaluation_governance: str
    pipeline_steps: list[str]
    preprocessing: str
    input_features: int
    active_features: int
    artifact_sha256_prefix: str


class PredictResponse(BaseModel):
    filename: str
    file_size_bytes: int
    prediction: Literal[0, 1]
    predicted_label: Literal["not_cheater", "cheater"]
    window_assessment: str
    score: PredictionScore
    model_provenance: ModelProvenance
    window_summary: WindowTelemetrySummary
    inference_time_ms: float
    limitations: list[str]
