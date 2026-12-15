# Stage 04 Independent Audit Report

**Project:** CS2 Cheat Detection Machine Learning project  
**Audit date:** 14 December 2026  
**Scope:** Reorganized notebooks 04A–04E, original Stage 04 training notebook, all generated Stage 04 figures (48 PNG files), Stage 04 metric CSVs and metadata, and the supplied `Machine-Learning-Sections-2026.zip` course materials.  
**Review mode:** Read-only inspection of notebook source, saved outputs, report artifacts, figure files, and course material contents. No notebook was executed; no training, model fitting, or Stage 05 activity was performed.

## Overall assessment

Stage 04 is organized into five sensible learning modules, uses group-aware cross-validation on the training split, and preserves the saved validation metric results consistently. The figures are generally accurate, readable, and useful for comparing tradeoffs. The mathematical explanations broadly align with the supplied course content on Logistic Regression, Naive Bayes, Decision Trees, and SVMs.

The work is **not ready for approval as written**. The original training notebook and each reorganized notebook describe the test split as “completely untouched” or “strictly untouched,” but the original notebook explicitly creates `X_test` and `y_test` and includes the test split in a numeric/finiteness integrity loop. The reorganized notebooks each read the entire feature Parquet file into `full_df` before selecting validation rows, so test rows and labels are resident in memory briefly even though `full_df` is then deleted. I found no evidence that test predictions, test metrics, test-driven tuning, or test-based model selection were performed. The accurate conclusion is therefore: **the test set was not used for model fitting or reported evaluation, but it was accessed for integrity checks and loaded incidentally by the reorganized notebooks.**

Other material corrections are needed: the LR notebook treats a smooth probability histogram as proof of calibration; the class-weight study changes other selected hyperparameters in some comparisons; and the validation threshold sweep is easy to misread as final model optimization despite the notebook's explicit exploratory warning. These are fixable without retraining or using the test set.

## Confirmed findings

### High priority — test-set isolation is described inaccurately

**Evidence:** Original `04_Model_Training_and_Tuning.ipynb`, cell 9, constructs `X_test` and `y_test` and iterates over `("Test (LOCKED)", X_test, y_test)` to check numeric types, NaNs, infinities, and X/y row counts. It then says the arrays are sealed and will not be referenced again. In 04A–04D and 04E setup cells, `pd.read_parquet(FEATURES_PATH)` reads the full dataset, then extracts `split == "val"` and deletes `full_df`; the code comments nevertheless say the test set was not loaded or touched.

**Impact:** The checks do not constitute model leakage into fitting or evaluation, but they violate the literal “untouched” claim and consume test labels/features. This matters for an audit trail in which the final test split is supposed to remain sealed until Stage 05.

**Correction:** State that the test split received only a one-time schema/finiteness inspection in the original experiment and was not used to train, tune, select, or score models. If strict isolation is required, revise the data-loading pattern before any future rerun so it reads only the validation rows/columns needed, and remove the test integrity pass. Do not claim the existing run was untouched.

### High priority — LR calibration is not demonstrated

**Evidence:** 04A sections 6, 10, 11, and 12, including the “Sigmoid Mapping & Predicted Probability Distribution” interpretation, call the probabilities “well-calibrated” or say the smooth distribution demonstrates calibrated uncertainty. The supporting evidence is a histogram and the fraction of predictions between 5% and 95%; there is no reliability diagram, calibration slope/intercept, Brier score, or held-out calibration procedure. The selected LR also uses `class_weight="balanced"`, which changes the class weighting relative to the natural prevalence and makes raw probability calibration especially unsafe to assume.

**Impact:** Discrimination/ranking and calibration are different properties. The saved PR-AUC and ROC-AUC support ranking quality, not statements such as “an 85% score means an 85% chance.” This overstatement also appears in the 04E final comparison, which describes LR probabilities as well calibrated.

**Correction:** Replace “well-calibrated” with “probability-valued scores” or “scores with useful ranking performance” unless calibration is measured on a suitable held-out/grouped calibration procedure. Keep any calibration fit away from the final test set.

### High priority — class-weight effect is confounded with other hyperparameter changes

**Evidence:** `stage04_class_imbalance_comparison.csv` labels rows as the best parameters *within* each class-weight setting. Some pairs change parameters other than `class_weight`: LR changes `solver` (`newton-cholesky` vs `lbfgs`); entropy tree changes `min_samples_leaf` and `min_samples_split`; several rows likewise have independently selected settings. 04A’s chart and interpretation present the comparison as the impact of class weighting, while the original notebook describes it as a controlled study.

**Impact:** The measured difference is the effect of the whole setting chosen within each class-weight search, not the isolated causal effect of changing class weight. Statements attributing precision, recall, or balanced-accuracy shifts to class weighting alone are stronger than the design supports.

**Correction:** Rename the result “best configuration with each class-weight option” and describe it as a comparison of tuned configurations; or make an isolated comparison by holding all other hyperparameters fixed. Label the latter as a new analysis if it is ever performed.

### Medium priority — validation threshold analysis creates selection optimism if promoted to a final choice

**Evidence:** 04E sections F/G and charts 19–20 sweep 91 probability cutoffs (0.05–0.95) and 81 SVM margin cutoffs (−2 to +2), then report the best observed validation F1 for each of ten models. The notebook does clearly label this as exploratory and says no final threshold/model is selected.

**Impact:** The warning is appropriate, and the test set is not scored. However, if a peak threshold or winner is later selected from these curves, its reported validation F1 is an optimized-on-validation result and will be optimistic. The SVM sweep is also restricted to a fixed margin interval; it is a sensitivity view over that interval, not necessarily the global F1 maximum.

**Correction:** Retain the “exploratory” label next to any copied figures/results. Choose any operating threshold using training-only grouped CV or a dedicated calibration/threshold split, then use Stage 05 test only for final evaluation. State explicitly that SVM thresholds shown are limited to [−2, +2].

### Medium priority — several scientific interpretations are stated more strongly than the saved analysis supports

- 04B says GaussianNB ranks lower because the telemetry features violate Gaussian normality. No feature-wise distribution or residual/normality analysis is shown in that notebook to establish this as the cause. The outcome is consistent with model mismatch, but the cause is a hypothesis. Present it as such or add supporting train-only diagnostics.
- 04A’s statement that LR’s probability histogram “demonstrates well-calibrated uncertainty” is the clearest case; probability smoothness alone is not calibration evidence.
- 04B describes Bernoulli/Multinomial as “decisively” outperforming GaussianNB. Their AP difference is about 3.6 percentage points on one validation split, but there are no confidence intervals or grouped resampling results to support “decisively.” Use “higher on this validation split.”
- 04E describes the top model differences as meaningful and emphasizes exact rank ordering. The top validation PR-AUC gap is small (RBF SVM 89.85%, LR 89.26%, linear SVM 89.20%); no group-level uncertainty estimates are reported. Avoid implying that close rank differences establish a robust population-level winner.

### Low priority — average precision is labeled generically as PR-AUC

The code correctly computes `average_precision_score`, while the artifacts and plots mostly call it “PR-AUC.” Average Precision is a particular stepwise summary of the precision–recall curve and need not equal trapezoidal area under the plotted curve. The notebook does occasionally write “PR-AUC / Average Precision,” which helps, but consistent naming would prevent confusion. Prefer “Average Precision (AP; used as the PR summary)” or explicitly define the convention once.

### Low priority — rerunning the study notebooks is not strictly read-only

The 04A–04D setup cells call `FIGURES_DIR.mkdir(...)`; 04E also creates the confusion-matrix subdirectory, and plot cells call `savefig`. This does not affect the audit, but contradicts a strict “load-only/no changes” characterization when a student reruns the notebooks. These actions overwrite or create report figures. Explain the output behavior at the top of each notebook, or add a save toggle for presentation-only runs.

## Findings by notebook

### 04A — Logistic Regression

**Strengths:** Clear progression from classification intuition to log-odds, sigmoid, threshold, log loss, regularization, and the fitted pipeline. The validation confusion matrix and curves are labeled with positive class 1. Saved counts and scores match the comparison CSV. The displayed coefficient directions are appropriate for standardized features, with sensible cautions about correlated predictors.

**Corrections:** Remove the unverified calibration claims; qualify the class-weight “controlled effect” because solver settings differ; soften the causal explanation for the validation false negatives (the player-level label caveat is plausible context, not proven explanation for those individual errors). State that standardized coefficients are conditional model associations, not causal evidence or standalone feature importance. The written equation’s `C` penalty scaling should be identified as a conceptual regularized objective rather than an exact scikit-learn implementation-level objective across solvers.

**Study fit:** Strong, approachable baseline module, though it is long. The introductory label description could more prominently say the dataset label is player-level and does not prove that the particular kill window contains cheating behavior.

### 04B — Naive Bayes

**Strengths:** Covers Bayes’ rule, conditional independence, and all three variants; explains why the variants need different input transformations; validates the saved confusion matrices and uses appropriate PR/ROC comparisons. The probability histogram is a useful illustration of extreme scores, provided it is not called a calibration test.

**Corrections:** Present non-Gaussian feature distributions as an untested explanation unless supported by diagnostics. “Decisively outperform” should be replaced by a split-specific comparison. Clarify that Bernoulli binarization after standardization at zero effectively thresholds each retained feature at its training mean, not at the original feature’s raw zero.

**Study fit:** Good breadth for a student who already understands probability and distributions. It covers three distinct models, so this assignment is denser than the LR or tree module.

### 04C — Decision Trees

**Strengths:** Solid explanations of node impurity, weighted split reduction, depth, pre-pruning, and the distinction between Gini and entropy. The theoretical curve is consistent with the stated formulas; the readable trees, importance plots, and validation confusion matrices are coherent with the saved metrics. No feature scaling for tree splits is correct.

**Corrections:** Make clear that the displayed top-three-level diagrams are truncated views, not complete fitted trees. Describe impurity-based importances as split-use summaries that can favor high-cardinality/continuous variables and can be unstable across correlated features; they are not causal rankings. The entropy-tree class-weight comparison changes other tree constraints, as noted above.

**Study fit:** Clear and presentation-friendly. The diagrams are legible at full size, though the top-level plots necessarily omit much of each full decision rule.

### 04D — Support Vector Machines

**Strengths:** Covers margin, support vectors, soft margin, `C`, and the linear/polynomial/RBF/sigmoid kernel families in line with the Section 9 material. Scaling is correctly inside the pipeline; signed decision scores are used for ROC/PR ranking rather than pretending they are probabilities. Runtime, support-vector count, and model-size comparisons are useful practical context.

**Corrections:** Explain that `LinearSVC` and `SVC(kernel="linear")` are related linear classifiers but use different optimization implementations/objectives, so their runtime/model comparisons are not a pure kernel-only comparison. The margin distribution chart clips its x-axis to percentiles; say that it hides tail extent. The threshold chart covers only [−2, +2].

**Study fit:** Technically sound but probably the densest single-topic module: four kernels, two estimator implementations, margin geometry, and high runtime figures. Add a one-page summary/table of which estimator and kernel answers which question.

### 04E — Model Comparison and Visualization

**Strengths:** Centralizes all ten configurations, provides threshold-free and thresholded metrics, labels class and denominator clearly in confusion matrices, and includes false-positive/false-negative counts and measured compute/storage context. The ROC, PR, heatmap, and confusion-matrix figures agree with the saved metrics. The final threshold section explicitly says it is exploratory.

**Corrections:** Repeat the calibration caveat in the final efficiency comparison. Keep the threshold curves explicitly exploratory if circulated separately. Report uncertainty for close validation rankings if a definitive winner is claimed; grouped resampling by match is more appropriate than treating windows as independent. The chapter is an integrative synthesis, not a fifth algorithm, so the fifth student’s presentation assignment should be framed around model selection, metrics, errors, and tradeoffs rather than a separate method.

**Study fit:** Strong team synthesis resource, but it is much longer than a single-topic notebook and presumes familiarity with all four model-family notebooks.

## Visualization review: all 48 generated PNGs

I counted and visually inspected all 48 files in `reports/figures/stage04/`: 4 Logistic Regression figures; 4 Naive Bayes; 6 Decision Tree; 5 SVM; 19 central comparison figures plus 10 separate confusion matrices. The saved central figures numbered 01–08 and 10–20 are present; chart 09 is the ten individual confusion-matrix files.

- **Accuracy and data fidelity:** Confusion-matrix cell totals agree with 4,667 validation observations and the CSV’s TN/FP/FN/TP values. The 04E false-positive and false-negative bars use 2,436 legitimate and 2,231 cheater windows respectively. Model ranks and displayed metric values match the validation table and metadata.
- **Readability:** Individual plots are crisp and consistently styled. The 2×5 matrix is necessarily dense but still readable at full resolution; the separate matrices are much clearer. The 04E PR/ROC overlays have crowded legends, yet encode each model distinctly. Feature-name plots are compact; full-size rendering is needed for the longest labels.
- **Interpretation:** Truncated metric axes (for example accuracy and PR-AUC bar comparisons) magnify visual differences; the numerical labels and axis ticks are visible, but captions should remind readers that the axes do not start at zero. The heatmap supports broad comparison but should not be treated as uncertainty evidence. The threshold curves correctly separate probability and signed-margin scales.
- **Caveats:** The LR histogram does not establish calibration. The decision-tree importance plots are descriptive, not causal. The threshold plots are validation-optimized exploratory diagnostics. Those are interpretation limits, not plotting arithmetic errors.

## Technical and reproducibility summary

- **Model/CV protocol:** The original notebook’s source and saved metadata show 5-fold `StratifiedGroupKFold` on 20,176 training windows and 221 groups, with no overlap between each fold’s training/validation groups. Pipelines keep variance filtering/scaling/binarization within each fit, which is the correct way to avoid fold-level preprocessing leakage.
- **Reported metrics:** The two supplied CSVs and JSON metadata are mutually consistent for the ten model rows. The class confusion matrices sum to 4,667; the rank ordering is by validation AP/PR-AUC as specified. The 48 saved plots reflect the same values.
- **Validation use:** Validation is used repeatedly to evaluate all ten models and to inspect many thresholds. That is acceptable for model comparison, but it makes validation results selection-sensitive if used to choose a final model/threshold. The held-out test remains necessary for the final unbiased Stage 05 report.
- **Notebook execution state:** Saved versions of the original and all five reorganized notebooks have executed code cells and no recorded error outputs (19/19 original code cells; 8, 8, 9, 9, and 17 code cells for 04A–04E). This is an inspection of saved execution records only; no cell was rerun during this audit.
- **Reproducibility limitation:** The notebooks rely on adjacent model/data/report artifacts and on a working directory from which `find_project_root` can locate the project. Metadata records Python 3.12.4 and scikit-learn 1.10.0, but no lockfile/environment rebuild was attempted in this read-only review. Saved artifacts make the study notebooks reviewable, but they are not self-contained teaching notebooks if the model and data files are absent.

## Course-material consistency

The supplied archive contains sections 1–9, including Section 5 Logistic Regression notebooks, Section 6 Naive Bayes materials, Section 7 decision-tree and pruning materials, and Section 9 SVM slides/code. The reorganized notebooks cite those sections and follow their core ideas:

- Logistic Regression: sigmoid, log odds, binary cross-entropy, threshold-based classification.
- Naive Bayes: Bayes’ theorem, class priors/likelihoods, conditional-independence assumption, Gaussian/Bernoulli/Multinomial variants.
- Decision Trees: impurity-based splits, depth control, and pre-pruning concepts from the lecture/pruning resources.
- SVM: hyperplanes, margins, support vectors, soft-margin `C`, and kernel intuition.

The project’s grouped split and grouped CV are suitable extensions for match-correlated gameplay samples; they are methodologically more appropriate than blindly copying the course examples’ ordinary random train/test split. I found no major conflict with the supplied course theory. The main concern is the notebook’s own overstatement of what the data demonstrates, especially calibration and causes of model differences.

## Suitability for five students

The split into five files is workable for five independent study/presentation assignments: LR, NB, trees, SVM, and a cross-model comparison. The module boundaries are clear and the learning content is substantial. Workload is uneven: 04B includes three variants; 04D includes four kernel approaches and the `LinearSVC`/`SVC` distinction; 04E synthesizes all models and assumes access to their outputs. The fifth assignment should therefore focus on evaluation and tradeoffs and should not be described as an independent algorithm. A common one-page project/data/method summary and consistent time/slide limits would improve fairness.

## Recommended corrections by severity

1. **P1 — Correct all “test completely untouched” language.** Accurately disclose the original test integrity inspection and the full-Parquet read in the reorganized notebooks. If strict no-read isolation is required, adjust the future loading path and remove test-set integrity checks before a future rerun.
2. **P1 — Remove or substantiate probability-calibration claims.** Histograms, AP, and ROC-AUC are not calibration evidence; correct LR and 04E text. Do not calibrate on the final test set.
3. **P1 — Reframe the class-weight analysis.** Call it a comparison of best tuned configurations per weight, or isolate `class_weight` while fixing other settings; update any causal claims.
4. **P2 — Keep threshold tuning exploratory.** State the bounded SVM threshold search and do not report its peak as an unbiased estimate. Use train-only grouped CV/dedicated calibration data for any future final threshold choice.
5. **P2 — Qualify model-cause and ranking claims.** Say GaussianNB’s lower score is consistent with distribution mismatch rather than proven to be caused by it; avoid “decisively” and definitive claims for close ranks without uncertainty estimates.
6. **P2 — Add uncertainty around close model comparisons.** Consider match-group bootstrap intervals or repeated grouped evaluation on training-only resamples, and report group-level rather than window-independent uncertainty.
7. **P3 — Standardize AP terminology and chart caveats.** Define AP/PR-AUC convention; identify truncated axes, truncated tree diagrams, impurity-importance limits, and SVM percentile clipping.
8. **P3 — Improve presentation balance and rerun expectations.** Add concise topic summaries for NB/SVM, position 04E as a synthesis assignment, and disclose that rerunning cells writes/overwrites figures.
9. iam ahmed.
10. I am Mahmoud mostafa
## Verdict

**NEEDS REVISION**

The core experiment and saved validation results are internally consistent, and I found no evidence that test data entered model fitting, cross-validation, threshold scoring, or reported test evaluation. However, the strict untouched-test claim is contradicted by recorded code, and the calibration and class-weight interpretations need correction before this can be presented as a comprehensive, methodologically precise audit trail.
