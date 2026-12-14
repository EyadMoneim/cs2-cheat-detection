"""Static governance constants, disclaimers, and whitelisted evaluation figures."""

from __future__ import annotations

OFFICIAL_MODEL_ID = "svm_rbf"
BONUS_MODEL_ID = "random_forest_bonus"

STANDARD_LIMITATIONS: tuple[str, ...] = (
    "Predictions apply strictly to the supplied 256-tick gameplay context window and must never be treated as proof that a player cheated.",
    "The training dataset (CS2CD cdata) uses weak player-level labels: not every gameplay window from a flagged player exhibits anomalous behavior.",
    "This classifier is strictly binary (cheater vs. not_cheater) and does not identify aimbot, wallhack, or any specific cheat subtype.",
    "This application is an academic machine learning demonstration, not a production anti-cheat enforcement or ban system.",
)

# Strictly whitelisted frozen report figures mapped to relative paths under reports/figures/
WHITELISTED_FIGURES: dict[str, dict[str, str]] = {
    "stage05_svm_rbf_roc": {
        "relative_path": "stage05/stage05_02_roc_curve.png",
        "title": "RBF SVM — Stage 05 Frozen Test ROC Curve",
        "split": "test",
        "model_id": "svm_rbf",
        "caption": "Frozen Stage 05 test-set ROC curve (4,754 windows across 48 match groups; ROC-AUC = 0.8643).",
    },
    "stage05_svm_rbf_pr": {
        "relative_path": "stage05/stage05_03_pr_curve.png",
        "title": "RBF SVM — Stage 05 Frozen Test Precision-Recall Curve",
        "split": "test",
        "model_id": "svm_rbf",
        "caption": "Frozen Stage 05 test-set Precision-Recall curve (4,754 windows; Average Precision = 0.9332; baseline prevalence = 0.6529).",
    },
    "stage05_svm_rbf_cm": {
        "relative_path": "stage05/stage05_01_confusion_matrix.png",
        "title": "RBF SVM — Stage 05 Frozen Test Confusion Matrix",
        "split": "test",
        "model_id": "svm_rbf",
        "caption": "Frozen Stage 05 test-set confusion matrix at decision margin 0.0 (TN=1,416, FP=234, FN=867, TP=2,237).",
    },
    "stage04_rf_roc": {
        "relative_path": "stage04/random_forest/04F_03_roc_curve.png",
        "title": "Random Forest (Bonus) — Stage 04F Validation ROC Curve",
        "split": "validation",
        "model_id": "random_forest_bonus",
        "caption": "Stage 04F validation-set ROC curve (4,667 windows across 48 match groups; ROC-AUC = 0.8836). Not evaluated on test.",
    },
    "stage04_rf_pr": {
        "relative_path": "stage04/random_forest/04F_02_pr_curve.png",
        "title": "Random Forest (Bonus) — Stage 04F Validation Precision-Recall Curve",
        "split": "validation",
        "model_id": "random_forest_bonus",
        "caption": "Stage 04F validation-set Precision-Recall curve (4,667 windows; Average Precision = 0.9065; val prevalence = 0.4780). Not evaluated on test.",
    },
    "stage04_all_roc": {
        "relative_path": "stage04/04E_07_roc_curves_all_models.png",
        "title": "Stage 04 Classical Models — Validation ROC Curves",
        "split": "validation",
        "model_id": "all_stage04",
        "caption": "Validation-split ROC curve overlay across all 10 Stage 04 classical models (4,667 windows).",
    },
    "stage04_all_pr": {
        "relative_path": "stage04/04E_08_pr_curves_all_models.png",
        "title": "Stage 04 Classical Models — Validation Precision-Recall Curves",
        "split": "validation",
        "model_id": "all_stage04",
        "caption": "Validation-split Precision-Recall curve overlay across all 10 Stage 04 classical models (4,667 windows).",
    },
    "stage04_svm_roc_pr": {
        "relative_path": "stage04/04D_svm_roc_pr_curves.png",
        "title": "SVM Kernel Family — Stage 04 Validation ROC & PR Curves",
        "split": "validation",
        "model_id": "svm_rbf",
        "caption": "Validation-split ROC and Precision-Recall curves for all 4 SVM kernels (Linear, RBF, Polynomial, Sigmoid).",
    },
    "stage04_lr_cm_curves": {
        "relative_path": "stage04/04A_confusion_matrix_and_curves.png",
        "title": "Logistic Regression — Stage 04 Validation Curves & Confusion Matrix",
        "split": "validation",
        "model_id": "logistic_regression",
        "caption": "Validation-split ROC, Precision-Recall, and confusion matrix for tuned L2 Logistic Regression.",
    },
    "stage04_dt_roc_pr": {
        "relative_path": "stage04/04C_dt_roc_pr_curves.png",
        "title": "Decision Trees — Stage 04 Validation ROC & PR Curves",
        "split": "validation",
        "model_id": "decision_tree_gini",
        "caption": "Validation-split ROC and Precision-Recall curves for tuned Gini and Entropy Decision Trees.",
    },
    "stage04_nb_roc_pr": {
        "relative_path": "stage04/04B_nb_roc_pr_curves.png",
        "title": "Naive Bayes Family — Stage 04 Validation ROC & PR Curves",
        "split": "validation",
        "model_id": "multinomial_nb",
        "caption": "Validation-split ROC and Precision-Recall curves for GaussianNB, MultinomialNB, and BernoulliNB.",
    },
}
