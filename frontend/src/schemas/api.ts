export interface ApiErrorBody {
  code: string;
  message: string;
  details?: Record<string, unknown>;
}

export interface HealthModelStatus {
  model_id: string;
  display_name: string;
  role: 'official' | 'bonus';
  loaded: boolean;
  input_features: number;
  active_features: number;
  artifact_sha256_prefix: string;
}

export interface HealthResponse {
  status: 'ok' | 'degraded';
  service: string;
  version: string;
  official_model_id: string;
  stage03_pipeline_ready: boolean;
  raw_input_shape: [number, number];
  engineered_feature_count: number;
  max_upload_bytes: number;
  loaded_models: HealthModelStatus[];
  runtime: Record<string, string>;
}

export interface ModelScoreSemantics {
  score_type: 'decision_function' | 'predict_proba';
  decision_threshold: number;
  unit_label: string;
  is_calibrated_probability: boolean;
  description: string;
}

export interface ModelSummary {
  model_id: string;
  display_name: string;
  algorithm: string;
  configuration: string;
  role: 'official' | 'bonus';
  role_label: string;
  evaluation_governance: string;
  has_frozen_test_evaluation: boolean;
  preprocessing: string;
  pipeline_steps: string[];
  hyperparameters: Record<string, unknown>;
  input_features: number;
  active_features: number;
  dropped_zero_variance_features: string[];
  artifact_sha256_prefix: string;
  score_semantics: ModelScoreSemantics;
}

export interface ModelsListResponse {
  official_model_id: string;
  models: ModelSummary[];
}

export interface SplitOverview {
  split: 'train' | 'val' | 'test';
  label: string;
  samples: number;
  groups: number;
  cheater_count: number;
  not_cheater_count: number;
  cheater_ratio: number;
  purpose: string;
}

export interface ConfusionMatrixData {
  tn: number;
  fp: number;
  fn: number;
  tp: number;
  total: number;
}

export interface EvaluationMetrics {
  average_precision: number;
  roc_auc: number;
  accuracy: number;
  balanced_accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  specificity: number;
  false_positive_rate?: number | null;
  false_negative_rate?: number | null;
  negative_predictive_value?: number | null;
  inference_time_sec?: number | null;
}

export interface ModelComparisonRow {
  rank_val_ap: number;
  model_id: string;
  algorithm: string;
  configuration: string;
  display_name: string;
  role: string;
  is_official: boolean;
  is_bonus: boolean;
  has_frozen_test_evaluation: boolean;
  preprocessing: string;
  best_hyperparameters: string;
  score_type: string;
  cv_ap_mean: number;
  cv_ap_std: number;
  validation_metrics: EvaluationMetrics;
  validation_confusion_matrix: ConfusionMatrixData;
  final_fit_time_sec: number;
  cv_search_time_sec: number;
}

export interface DashboardOverviewResponse {
  project_title: string;
  project_subtitle: string;
  official_model_id: string;
  official_model_name: string;
  bonus_model_id: string;
  bonus_model_name: string;
  dataset: {
    primary_cohort: string;
    total_windows: number;
    total_match_groups: number;
    cheater_windows: number;
    not_cheater_windows: number;
    cheater_prevalence: number;
    excluded_ncdata_windows: number;
    group_overlap: number;
    split_strategy: string;
  };
  splits: SplitOverview[];
  feature_pipeline: {
    raw_ticks: number;
    raw_features: number;
    raw_values_per_window: number;
    engineered_features: number;
    active_features_post_vt: number;
    dropped_zero_variance_features: string[];
    dimensionality_reduction_pct: number;
    aggregation_groups: Array<{
      name: string;
      raw: number;
      stats: number;
      engineered: number;
    }>;
  };
  official_test_summary: {
    split: string;
    split_label: string;
    metrics: EvaluationMetrics;
    confusion_matrix: ConfusionMatrixData;
    n_support_vectors: number;
    score_type: string;
    decision_boundary: number;
  };
  official_validation_summary: {
    split: string;
    split_label: string;
    cv_ap_mean: number;
    cv_ap_std: number;
    metrics: EvaluationMetrics;
    confusion_matrix: ConfusionMatrixData;
  };
  bonus_validation_summary: {
    split: string;
    split_label: string;
    cv_ap_mean: number;
    cv_ap_std: number;
    metrics: EvaluationMetrics;
    confusion_matrix: ConfusionMatrixData;
    delta_val_ap_vs_official: number;
  };
  model_highlights: ModelComparisonRow[];
  academic_context: string[];
}

export interface ClassImbalanceComparisonItem {
  model: string;
  class_weight: string;
  best_params: string;
  cv_ap: number;
  val_accuracy: number;
  val_precision: number;
  val_recall: number;
  val_f1: number;
  val_balanced_accuracy: number;
  val_roc_auc: number;
  val_ap: number;
}

export interface EvaluationModelsResponse {
  official_model_id: string;
  bonus_model_id: string;
  validation_split_summary: {
    split: string;
    samples: number;
    groups: number;
    cheater_count: number;
    not_cheater_count: number;
    positive_prevalence: number;
  };
  test_split_summary: {
    split: string;
    samples: number;
    groups: number;
    cheater_count: number;
    not_cheater_count: number;
    positive_prevalence: number;
    evaluated_models: string[];
  };
  governance_notes: string[];
  models: ModelComparisonRow[];
  official_test_metrics: EvaluationMetrics;
  official_test_confusion_matrix: ConfusionMatrixData;
  class_imbalance_comparison: ClassImbalanceComparisonItem[];
}

export interface FigureReference {
  figure_id: string;
  title: string;
  split: string;
  caption: string;
  url: string;
}

export interface DecisionScoreSubset {
  subset: string;
  n: number;
  mean: number;
  std: number;
  min: number;
  p25: number;
  median: number;
  p75: number;
  max: number;
  pct_within_abs_0_5: number;
}

export interface GroupErrorRecord {
  group_id: string;
  match_id: string;
  n_windows: number;
  n_players: number;
  n_cheater: number;
  n_not_cheater: number;
  cheater_prevalence: number;
  tp: number;
  tn: number;
  fp: number;
  fn: number;
  total_errors: number;
  error_rate: number;
  accuracy: number;
  fpr: number | null;
  fnr: number | null;
  share_of_all_test_errors_pct: number;
}

export interface FeatureImportanceEntry {
  rank: number;
  feature: string;
  importance_mean: number;
  importance_std: number;
  cumulative_importance: number;
}

export interface FrozenTestEvaluationDetail {
  split: 'test';
  samples: number;
  groups: number;
  cheater_count: number;
  not_cheater_count: number;
  positive_prevalence: number;
  protocol: Record<string, unknown>;
  metrics: EvaluationMetrics;
  confusion_matrix: ConfusionMatrixData;
  classwise_metrics: Record<
    string,
    { precision: number; recall: number; f1: number; support: number }
  >;
  decision_score_summary: DecisionScoreSubset[];
  group_error_summary: Record<string, unknown>;
  group_errors: GroupErrorRecord[];
}

export interface ModelEvaluationDetailResponse {
  model_id: string;
  display_name: string;
  algorithm: string;
  configuration: string;
  role: string;
  is_official: boolean;
  is_bonus: boolean;
  preprocessing: string;
  best_hyperparameters: string;
  score_type: string;
  cv_ap_mean: number;
  cv_ap_std: number;
  validation_samples: number;
  validation_groups: number;
  validation_metrics: EvaluationMetrics;
  validation_confusion_matrix: ConfusionMatrixData;
  test_evaluation: FrozenTestEvaluationDetail | NoneOr<FrozenTestEvaluationDetail>;
  test_evaluation_note: string;
  feature_importance: FeatureImportanceEntry[] | null;
  feature_importance_note: string;
  figures: FigureReference[];
}

type NoneOr<T> = T | null;

export interface WindowTelemetrySummary {
  ticks: number;
  raw_features: number;
  engineered_features: number;
  detected_map: string;
  primary_weapon: string;
  shots_fired: number;
  kills_in_window: number;
  headshot_kill: boolean;
  wallbang_kill: boolean;
  smoke_kill: boolean;
  mean_attacker_vel: number;
  max_yaw_delta: number;
}

export interface ValidateWindowResponse {
  valid: boolean;
  filename: string;
  file_size_bytes: number;
  checks_passed: string[];
  window_summary: WindowTelemetrySummary;
  message: string;
}

export interface PredictionScore {
  value: number;
  score_type: 'decision_function' | 'predict_proba';
  decision_threshold: number;
  unit_label: string;
  is_calibrated_probability: boolean;
  interpretation: string;
}

export interface ModelProvenance {
  model_id: string;
  display_name: string;
  role: 'official' | 'bonus';
  role_label: string;
  evaluation_governance: string;
  pipeline_steps: string[];
  preprocessing: string;
  input_features: number;
  active_features: number;
  artifact_sha256_prefix: string;
}

export interface PredictResponse {
  filename: string;
  file_size_bytes: number;
  prediction: 0 | 1;
  predicted_label: 'not_cheater' | 'cheater';
  window_assessment: string;
  score: PredictionScore;
  model_provenance: ModelProvenance;
  window_summary: WindowTelemetrySummary;
  inference_time_ms: number;
  limitations: string[];
}

export interface AnalysisHistoryEntry {
  id: string;
  timestamp: string;
  filename: string;
  file_size_bytes: number;
  prediction: 0 | 1;
  predicted_label: 'not_cheater' | 'cheater';
  score_value: number;
  score_type: 'decision_function' | 'predict_proba';
  score_unit_label: string;
  model_id: string;
  model_display_name: string;
  model_role: 'official' | 'bonus';
  artifact_sha256_prefix: string;
  detected_map: string;
  inference_time_ms: number;
}
