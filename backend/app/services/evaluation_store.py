"""Read-only loader for frozen Stage 04, Stage 04F, and Stage 05 evaluation artifacts.

Strictly reads existing approved JSON/CSV reports and never triggers model
retraining, tuning, threshold optimization, or test-set inference.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.constants import (
    BONUS_MODEL_ID,
    OFFICIAL_MODEL_ID,
    STANDARD_LIMITATIONS,
    WHITELISTED_FIGURES,
)
from backend.app.schemas.api import (
    ClassImbalanceComparisonItem,
    ConfusionMatrixData,
    DashboardOverviewResponse,
    DecisionScoreSubset,
    EvaluationMetrics,
    EvaluationModelsResponse,
    FeatureImportanceEntry,
    FigureReference,
    FrozenTestEvaluationDetail,
    GroupErrorRecord,
    ModelComparisonRow,
    ModelEvaluationDetailResponse,
    SplitOverview,
)


def _safe_float(val: str | None) -> float | None:
    if val is None or val.strip() == "":
        return None
    return float(val)


def _compute_specificity(tn: int, fp: int) -> float:
    denom = tn + fp
    return round(tn / denom, 6) if denom > 0 else 0.0


def _compute_fpr(tn: int, fp: int) -> float:
    denom = tn + fp
    return round(fp / denom, 6) if denom > 0 else 0.0


def _compute_fnr(tp: int, fn: int) -> float:
    denom = tp + fn
    return round(fn / denom, 6) if denom > 0 else 0.0


def _compute_npv(tn: int, fn: int) -> float:
    denom = tn + fn
    return round(tn / denom, 6) if denom > 0 else 0.0


class EvaluationStore:
    """Loads and serves all verified project evaluation metrics and figures."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._stage04_meta: dict[str, Any] = {}
        self._stage05_meta: dict[str, Any] = {}
        self._rf_meta: dict[str, Any] = {}
        self._comparison_rows: list[ModelComparisonRow] = []
        self._comparison_by_id: dict[str, ModelComparisonRow] = {}
        self._imbalance_rows: list[ClassImbalanceComparisonItem] = []
        self._rf_feature_importance: list[FeatureImportanceEntry] = []
        self._test_group_errors: list[GroupErrorRecord] = []

    def load_all(self) -> None:
        """Read all approved metric JSON and CSV artifacts into memory."""
        m_dir = self._settings.metrics_dir

        self._stage04_meta = json.loads(
            (m_dir / "stage04_experiment_metadata.json").read_text(encoding="utf-8")
        )
        self._stage05_meta = json.loads(
            (m_dir / "stage05" / "stage05_test_metrics.json").read_text(encoding="utf-8")
        )
        self._rf_meta = json.loads(
            (m_dir / "stage04" / "random_forest_validation_metrics.json").read_text(encoding="utf-8")
        )

        # 1. Combined 11-model validation comparison CSV (10 Stage 04 + 1 Stage 04F RF Bonus)
        comp_path = m_dir / "stage04" / "random_forest_model_comparison.csv"
        rows: list[ModelComparisonRow] = []
        with comp_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for r in reader:
                model_id = r["model_key"].strip()
                tn = int(r["Val TN"])
                fp = int(r["Val FP"])
                fn = int(r["Val FN"])
                tp = int(r["Val TP"])
                cm = ConfusionMatrixData(tn=tn, fp=fp, fn=fn, tp=tp, total=tn + fp + fn + tp)

                val_metrics = EvaluationMetrics(
                    average_precision=float(r["Val PR-AUC"]),
                    roc_auc=float(r["Val ROC-AUC"]),
                    accuracy=float(r["Val Accuracy"]),
                    balanced_accuracy=float(r["Val Balanced Accuracy"]),
                    precision=float(r["Val Precision"]),
                    recall=float(r["Val Recall"]),
                    f1=float(r["Val F1"]),
                    specificity=_compute_specificity(tn, fp),
                    false_positive_rate=_compute_fpr(tn, fp),
                    false_negative_rate=_compute_fnr(tp, fn),
                    negative_predictive_value=_compute_npv(tn, fn),
                )

                algorithm = r["Algorithm"].strip()
                configuration = r["Configuration"].strip()
                if model_id == OFFICIAL_MODEL_ID:
                    display_name = "RBF SVM (Official)"
                elif model_id == BONUS_MODEL_ID:
                    display_name = "Random Forest (Bonus)"
                elif algorithm == "Support Vector Machine":
                    display_name = f"SVM — {configuration}"
                elif algorithm == "Decision Tree":
                    display_name = f"Decision Tree — {configuration}"
                elif algorithm == "Naive Bayes":
                    display_name = configuration
                else:
                    display_name = algorithm

                row = ModelComparisonRow(
                    rank_val_ap=int(r["Rank"]),
                    model_id=model_id,
                    algorithm=algorithm,
                    configuration=configuration,
                    display_name=display_name,
                    role=r["Model Role"].strip(),
                    is_official=(model_id == OFFICIAL_MODEL_ID),
                    is_bonus=(model_id == BONUS_MODEL_ID),
                    has_frozen_test_evaluation=(model_id == OFFICIAL_MODEL_ID),
                    preprocessing=r["Preprocessing"].strip(),
                    best_hyperparameters=r["Best Hyperparameters"].strip(),
                    score_type=r["Score Type"].strip(),
                    cv_ap_mean=float(r["CV PR-AUC"]),
                    cv_ap_std=float(r["CV PR-AUC Std"]),
                    validation_metrics=val_metrics,
                    validation_confusion_matrix=cm,
                    final_fit_time_sec=float(r["Final Fit Time (s)"]),
                    cv_search_time_sec=float(r["CV Search Time (s)"]),
                )
                rows.append(row)

        self._comparison_rows = sorted(rows, key=lambda item: item.rank_val_ap)
        self._comparison_by_id = {item.model_id: item for item in self._comparison_rows}

        # 2. Class imbalance comparison CSV
        imb_path = m_dir / "stage04_class_imbalance_comparison.csv"
        self._imbalance_rows = []
        with imb_path.open("r", encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                self._imbalance_rows.append(
                    ClassImbalanceComparisonItem(
                        model=r["Model"].strip(),
                        class_weight=r["class_weight"].strip(),
                        best_params=r["Best Params (within weight)"].strip(),
                        cv_ap=float(r["CV PR-AUC"]),
                        val_accuracy=float(r["Val Accuracy"]),
                        val_precision=float(r["Val Precision"]),
                        val_recall=float(r["Val Recall"]),
                        val_f1=float(r["Val F1"]),
                        val_balanced_accuracy=float(r["Val Balanced Acc"]),
                        val_roc_auc=float(r["Val ROC-AUC"]),
                        val_ap=float(r["Val PR-AUC"]),
                    )
                )

        # 3. Random Forest descriptive impurity feature importance CSV (top 25)
        rf_imp_path = m_dir / "stage04" / "random_forest_feature_importance.csv"
        self._rf_feature_importance = []
        with rf_imp_path.open("r", encoding="utf-8", newline="") as fh:
            for i, r in enumerate(csv.DictReader(fh)):
                if i >= 25:
                    break
                self._rf_feature_importance.append(
                    FeatureImportanceEntry(
                        rank=int(r["Rank"]),
                        feature=r["Feature"].strip(),
                        importance_mean=float(r["Importance_Mean"]),
                        importance_std=float(r["Importance_Std_Across_Trees"]),
                        cumulative_importance=float(r["Cumulative_Importance"]),
                    )
                )

        # 4. Stage 05 per-match group error analysis CSV (48 test groups)
        grp_path = m_dir / "stage05" / "stage05_test_group_error_analysis.csv"
        self._test_group_errors = []
        with grp_path.open("r", encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                self._test_group_errors.append(
                    GroupErrorRecord(
                        group_id=r["group_id"].strip(),
                        match_id=r["match_id"].strip(),
                        n_windows=int(r["n_windows"]),
                        n_players=int(r["n_players"]),
                        n_cheater=int(r["n_cheater"]),
                        n_not_cheater=int(r["n_not_cheater"]),
                        cheater_prevalence=float(r["cheater_prevalence"]),
                        tp=int(r["tp"]),
                        tn=int(r["tn"]),
                        fp=int(r["fp"]),
                        fn=int(r["fn"]),
                        total_errors=int(r["total_errors"]),
                        error_rate=float(r["error_rate"]),
                        accuracy=float(r["accuracy"]),
                        fpr=_safe_float(r.get("fpr")),
                        fnr=_safe_float(r.get("fnr")),
                        share_of_all_test_errors_pct=float(r["share_of_all_test_errors_pct"]),
                    )
                )

    def _build_official_test_metrics(self) -> tuple[EvaluationMetrics, ConfusionMatrixData]:
        tm = self._stage05_meta["test_metrics"]
        cm_raw = self._stage05_meta["confusion_matrix"]
        metrics = EvaluationMetrics(
            average_precision=float(tm["average_precision"]),
            roc_auc=float(tm["roc_auc"]),
            accuracy=float(tm["accuracy"]),
            balanced_accuracy=float(tm["balanced_accuracy"]),
            precision=float(tm["precision"]),
            recall=float(tm["recall"]),
            f1=float(tm["f1"]),
            specificity=float(tm["specificity_tnr"]),
            false_positive_rate=float(tm["false_positive_rate"]),
            false_negative_rate=float(tm["false_negative_rate"]),
            negative_predictive_value=float(tm["negative_predictive_value"]),
            inference_time_sec=float(tm["inference_time_sec"]),
        )
        cm = ConfusionMatrixData(
            tn=int(cm_raw["tn"]),
            fp=int(cm_raw["fp"]),
            fn=int(cm_raw["fn"]),
            tp=int(cm_raw["tp"]),
            total=int(cm_raw["total"]),
        )
        return metrics, cm

    def get_dashboard_overview(self) -> DashboardOverviewResponse:
        ds4 = self._stage04_meta["dataset"]
        dv5 = self._stage05_meta["dataset_verification"]
        test_metrics, test_cm = self._build_official_test_metrics()

        train_total = int(ds4["train_samples"])
        train_cheater = int(ds4["train_cheater_count"])
        train_legit = int(ds4["train_not_cheater_count"])

        val_total = int(ds4["val_samples"])
        val_cheater = int(ds4["val_cheater_count"])
        val_legit = int(ds4["val_not_cheater_count"])

        test_total = int(dv5["test_samples"])
        test_cheater = int(dv5["test_cheater_count"])
        test_legit = int(dv5["test_not_cheater_count"])

        total_cdata = int(ds4["total_samples"])
        total_cheater = train_cheater + val_cheater + test_cheater
        total_legit = train_legit + val_legit + test_legit

        splits = [
            SplitOverview(
                split="train",
                label="Training Split",
                samples=train_total,
                groups=int(ds4["train_groups"]),
                cheater_count=train_cheater,
                not_cheater_count=train_legit,
                cheater_ratio=round(train_cheater / train_total, 4),
                purpose="Pipeline fitting & 5-fold StratifiedGroupKFold GridSearchCV",
            ),
            SplitOverview(
                split="val",
                label="Validation Split",
                samples=val_total,
                groups=int(ds4["val_groups"]),
                cheater_count=val_cheater,
                not_cheater_count=val_legit,
                cheater_ratio=round(val_cheater / val_total, 4),
                purpose="Model comparison & selection across all 11 Stage 04 / 04F models",
            ),
            SplitOverview(
                split="test",
                label="Frozen Test Split",
                samples=test_total,
                groups=int(dv5["test_groups"]),
                cheater_count=test_cheater,
                not_cheater_count=test_legit,
                cheater_ratio=round(test_cheater / test_total, 4),
                purpose="Single-pass frozen final evaluation of Official RBF SVM only",
            ),
        ]

        svm_row = self._comparison_by_id[OFFICIAL_MODEL_ID]
        rf_row = self._comparison_by_id[BONUS_MODEL_ID]

        return DashboardOverviewResponse(
            project_title="CS2 Intelligence Lab",
            project_subtitle=(
                "Supervised behavioral classification of 256-tick Counter-Strike 2 gameplay "
                "context windows using group-isolated match splits and Stage 03 feature aggregation."
            ),
            official_model_id=OFFICIAL_MODEL_ID,
            official_model_name="RBF SVM (SVC · C=5.0, γ=0.001)",
            bonus_model_id=BONUS_MODEL_ID,
            bonus_model_name="Random Forest (300 trees · Bonus)",
            dataset={
                "primary_cohort": "CS2CD cdata",
                "total_windows": total_cdata,
                "total_match_groups": int(ds4["train_groups"]) + int(ds4["val_groups"]) + int(dv5["test_groups"]),
                "cheater_windows": total_cheater,
                "not_cheater_windows": total_legit,
                "cheater_prevalence": round(total_cheater / total_cdata, 4),
                "excluded_ncdata_windows": 61_110,
                "group_overlap": 0,
                "split_strategy": "Two-stage GroupShuffleSplit by match group_id (70/15/15, seed=42)",
            },
            splits=splits,
            feature_pipeline={
                "raw_ticks": 256,
                "raw_features": 44,
                "raw_values_per_window": 11_264,
                "engineered_features": 233,
                "active_features_post_vt": 229,
                "dropped_zero_variance_features": list(ds4["zero_variance_train_features"]),
                "dimensionality_reduction_pct": round((1.0 - 233 / 11_264) * 100.0, 2),
                "aggregation_groups": [
                    {"name": "Continuous & Ordinal", "raw": 16, "stats": 12, "engineered": 192},
                    {"name": "State & Weapon Binary", "raw": 8, "stats": 2, "engineered": 16},
                    {"name": "Map Indicators", "raw": 15, "stats": 1, "engineered": 15},
                    {"name": "Combat Event Binary", "raw": 5, "stats": 2, "engineered": 10},
                ],
            },
            official_test_summary={
                "split": "test",
                "split_label": "Stage 05 Frozen Test (4,754 windows · 48 groups)",
                "metrics": test_metrics.model_dump(),
                "confusion_matrix": test_cm.model_dump(),
                "n_support_vectors": int(self._stage05_meta["selected_model"]["n_support_vectors_total"]),
                "score_type": "decision_function",
                "decision_boundary": 0.0,
            },
            official_validation_summary={
                "split": "validation",
                "split_label": "Stage 04 Validation (4,667 windows · 48 groups)",
                "cv_ap_mean": svm_row.cv_ap_mean,
                "cv_ap_std": svm_row.cv_ap_std,
                "metrics": svm_row.validation_metrics.model_dump(),
                "confusion_matrix": svm_row.validation_confusion_matrix.model_dump(),
            },
            bonus_validation_summary={
                "split": "validation",
                "split_label": "Stage 04F Validation Only (4,667 windows · 48 groups — Test Locked)",
                "cv_ap_mean": rf_row.cv_ap_mean,
                "cv_ap_std": rf_row.cv_ap_std,
                "metrics": rf_row.validation_metrics.model_dump(),
                "confusion_matrix": rf_row.validation_confusion_matrix.model_dump(),
                "delta_val_ap_vs_official": round(
                    rf_row.validation_metrics.average_precision - svm_row.validation_metrics.average_precision,
                    4,
                ),
            },
            model_highlights=self._comparison_rows,
            academic_context=list(STANDARD_LIMITATIONS),
        )

    def get_evaluation_models(self) -> EvaluationModelsResponse:
        ds4 = self._stage04_meta["dataset"]
        dv5 = self._stage05_meta["dataset_verification"]
        test_metrics, test_cm = self._build_official_test_metrics()

        return EvaluationModelsResponse(
            official_model_id=OFFICIAL_MODEL_ID,
            bonus_model_id=BONUS_MODEL_ID,
            validation_split_summary={
                "split": "validation",
                "samples": int(ds4["val_samples"]),
                "groups": int(ds4["val_groups"]),
                "cheater_count": int(ds4["val_cheater_count"]),
                "not_cheater_count": int(ds4["val_not_cheater_count"]),
                "positive_prevalence": round(int(ds4["val_cheater_count"]) / int(ds4["val_samples"]), 4),
            },
            test_split_summary={
                "split": "test",
                "samples": int(dv5["test_samples"]),
                "groups": int(dv5["test_groups"]),
                "cheater_count": int(dv5["test_cheater_count"]),
                "not_cheater_count": int(dv5["test_not_cheater_count"]),
                "positive_prevalence": round(float(dv5["test_positive_prevalence"]), 4),
                "evaluated_models": [OFFICIAL_MODEL_ID],
            },
            governance_notes=[
                "Stage 04 & Stage 04F metrics are measured on the 4,667-window validation split (48 match groups; 47.80% positive prevalence).",
                "Stage 05 test evaluation (4,754 windows; 48 match groups; 65.29% positive prevalence) was executed once strictly on the Official RBF SVM model.",
                "Bonus Random Forest achieved the highest validation Average Precision (0.9065 vs. 0.8985 for RBF SVM), but is intentionally withheld from test-set evaluation to preserve single-model test-set integrity.",
                "Average Precision (AP) is computed via scikit-learn's average_precision_score (stepwise precision-recall summary) and is not assumed identical to trapezoidal PR integration.",
            ],
            models=self._comparison_rows,
            official_test_metrics=test_metrics,
            official_test_confusion_matrix=test_cm,
            class_imbalance_comparison=self._imbalance_rows,
        )

    def _figures_for_model(self, model_id: str) -> list[FigureReference]:
        if model_id == OFFICIAL_MODEL_ID:
            fig_keys = ["stage05_svm_rbf_roc", "stage05_svm_rbf_pr", "stage04_svm_roc_pr"]
        elif model_id == BONUS_MODEL_ID:
            fig_keys = ["stage04_rf_roc", "stage04_rf_pr"]
        elif model_id.startswith("svm_"):
            fig_keys = ["stage04_svm_roc_pr", "stage04_all_roc", "stage04_all_pr"]
        elif model_id == "logistic_regression":
            fig_keys = ["stage04_lr_cm_curves", "stage04_all_roc", "stage04_all_pr"]
        elif model_id.startswith("decision_tree_"):
            fig_keys = ["stage04_dt_roc_pr", "stage04_all_roc", "stage04_all_pr"]
        elif model_id.endswith("_nb"):
            fig_keys = ["stage04_nb_roc_pr", "stage04_all_roc", "stage04_all_pr"]
        else:
            fig_keys = ["stage04_all_roc", "stage04_all_pr"]

        refs: list[FigureReference] = []
        for key in fig_keys:
            meta = WHITELISTED_FIGURES.get(key)
            if not meta:
                continue
            path = self._settings.figures_dir / meta["relative_path"]
            if path.is_file():
                refs.append(
                    FigureReference(
                        figure_id=key,
                        title=meta["title"],
                        split=meta["split"],
                        caption=meta["caption"],
                        url=f"/api/evaluation/figures/{key}",
                    )
                )
        return refs

    def get_model_evaluation_detail(self, model_id: str) -> ModelEvaluationDetailResponse | None:
        row = self._comparison_by_id.get(model_id)
        if row is None:
            return None

        ds4 = self._stage04_meta["dataset"]
        test_detail: FrozenTestEvaluationDetail | None = None
        if model_id == OFFICIAL_MODEL_ID:
            test_metrics, test_cm = self._build_official_test_metrics()
            dv5 = self._stage05_meta["dataset_verification"]
            subsets = [
                DecisionScoreSubset(
                    subset=item["Subset"],
                    n=int(item["n"]),
                    mean=float(item["mean"]),
                    std=float(item["std"]),
                    min=float(item["min"]),
                    p25=float(item["p25"]),
                    median=float(item["median"]),
                    p75=float(item["p75"]),
                    max=float(item["max"]),
                    pct_within_abs_0_5=float(item["pct_within_abs_0.5"]),
                )
                for item in self._stage05_meta["decision_score_summary"]
            ]
            test_detail = FrozenTestEvaluationDetail(
                samples=int(dv5["test_samples"]),
                groups=int(dv5["test_groups"]),
                cheater_count=int(dv5["test_cheater_count"]),
                not_cheater_count=int(dv5["test_not_cheater_count"]),
                positive_prevalence=float(dv5["test_positive_prevalence"]),
                protocol=dict(self._stage05_meta["evaluation_protocol"]),
                metrics=test_metrics,
                confusion_matrix=test_cm,
                classwise_metrics=dict(self._stage05_meta["classwise_metrics"]),
                decision_score_summary=subsets,
                group_error_summary=dict(self._stage05_meta["group_error_summary"]),
                group_errors=self._test_group_errors,
            )
            test_note = (
                "Official frozen Stage 05 single-pass test evaluation (4,754 windows across 48 "
                "unseen match groups; no retraining, tuning, or threshold adjustment on test)."
            )
        elif model_id == BONUS_MODEL_ID:
            test_note = (
                "Bonus Random Forest has Stage 04F validation results only. Per project evaluation "
                "governance, it was deliberately NOT evaluated on the frozen Stage 05 test split."
            )
        else:
            test_note = (
                "Stage 04 classical comparison model evaluated strictly on the validation split "
                "(4,667 windows). Only the Official RBF SVM underwent Stage 05 test evaluation."
            )

        if model_id == BONUS_MODEL_ID:
            feat_imp: list[FeatureImportanceEntry] | None = self._rf_feature_importance
            feat_imp_note = (
                "Top 25 active features ranked by mean decrease in Gini impurity across 300 trees "
                "(Stage 04F artifact). Interpret strictly as descriptive split-use summaries, not "
                "causal proof or unbiased marginal importance under correlated features."
            )
        elif model_id == OFFICIAL_MODEL_ID:
            feat_imp = None
            feat_imp_note = (
                "Non-linear RBF kernel SVMs operate in an implicit infinite-dimensional feature "
                "space and do not expose native global linear feature weights. No post-hoc "
                "permutation importance artifact was generated in Stage 05."
            )
        else:
            feat_imp = None
            feat_imp_note = (
                "No standalone serialized feature-importance table is stored in reports/metrics/ "
                "for this Stage 04 comparison model."
            )

        return ModelEvaluationDetailResponse(
            model_id=row.model_id,
            display_name=row.display_name,
            algorithm=row.algorithm,
            configuration=row.configuration,
            role=row.role,
            is_official=row.is_official,
            is_bonus=row.is_bonus,
            preprocessing=row.preprocessing,
            best_hyperparameters=row.best_hyperparameters,
            score_type=row.score_type,
            cv_ap_mean=row.cv_ap_mean,
            cv_ap_std=row.cv_ap_std,
            validation_samples=int(ds4["val_samples"]),
            validation_groups=int(ds4["val_groups"]),
            validation_metrics=row.validation_metrics,
            validation_confusion_matrix=row.validation_confusion_matrix,
            test_evaluation=test_detail,
            test_evaluation_note=test_note,
            feature_importance=feat_imp,
            feature_importance_note=feat_imp_note,
            figures=self._figures_for_model(model_id),
        )

    def resolve_figure_path(self, figure_id: str) -> Path | None:
        meta = WHITELISTED_FIGURES.get(figure_id)
        if not meta:
            return None
        candidate = (self._settings.figures_dir / meta["relative_path"]).resolve()
        figures_root = self._settings.figures_dir.resolve()
        if not str(candidate).startswith(str(figures_root)) or not candidate.is_file():
            return None
        return candidate
