# Stage 04 Audit Corrections Note

**Project:** CS2 Cheat Detection (University Machine Learning Project)  
**Reference Audit:** `stage04_independent_audit_report.md` (14 December 2026)  
**Scope:** Non-destructive documentation, scientific-wording, and chart-caption correction pass across the five reorganized Stage 04 notebooks (`04A`–`04E`).

---

## 1. Non-Destructive Preservation Confirmation

This correction pass was strictly a **documentation and presentation revision**, **not** a new experiment or model-training run:

- **No model retraining or hyperparameter tuning** was performed (no `.fit()` or `GridSearchCV`).
- **Existing trained model artifacts (`models/*.joblib`)** were preserved byte-for-byte unchanged.
- **Existing metric and metadata files (`reports/metrics/stage04_*.csv`, `stage04_experiment_metadata.json`)** were preserved byte-for-byte unchanged.
- **Existing dataset splits, labels, feature definitions, and `data/processed/cdata_window_features.parquet`** were preserved byte-for-byte unchanged.
- **Archival training notebook (`notebooks/04_Model_Training_and_Tuning.ipynb`)** and Stages 01–03 notebooks were preserved byte-for-byte unchanged.
- **Stage 05 was not started**, and no final winning model or deployment threshold was selected.

---

## 2. Test-Set Access & Parquet Loading Clarification (High Priority)

- **Audit finding:** Earlier wording described the test split as *"completely untouched"* or *"never accessed/loaded"*, whereas (1) the archival training notebook created `X_test`/`y_test` for a one-time numeric/finiteness/row-count integrity check, and (2) notebooks `04A`–`04E` call `pd.read_parquet("data/processed/cdata_window_features.parquet")` before filtering to `split == "val"` and deleting `full_df`.
- **Technical Parquet inspection:** Inspecting `data/processed/cdata_window_features.parquet` via `pyarrow.parquet.ParquetFile` confirmed **30 row groups** (`29,597` rows) in which **all 30 / 30 row groups** contain interleaved `train`/`val`/`test` split values (`split min = 'test'` or `'train'`, `max = 'val'`). Consequently, physical row-group pruning cannot guarantee zero test-row I/O without rewriting the processed Parquet file (prohibited here).
- **Correction applied across `04A`–`04E`:** Retained the existing loading behavior without modifying the Parquet artifact, removed all *"untouched"* / *"not loaded"* claims, and standardized the disclosure across every notebook's introduction, setup cell, and conclusions:
  > *"The test split was not used for model training, hyperparameter tuning, model selection, prediction generation, or performance evaluation in Stage 04. However, it was accessed during an initial data-integrity check in the original training workflow and was incidentally included in full-file loading by the reorganized notebooks."*

---

## 3. Summary of Audit Findings Addressed

### High Priority
1. **Test-set access & isolation wording (`04A`–`04E`):** Replaced all literal *"untouched"* / *"strictly locked"* / *"never accessed"* wording with the accurate disclosure above.
2. **Logistic Regression calibration claims (`04A`, `04E`, plus `04B` score histogram note):** Removed all claims that Logistic Regression outputs are *"well-calibrated"* or *"demonstrate calibrated uncertainty"*. Replaced with *"probability-valued model scores"*, *"predicted probability distribution"*, and *"validation ranking performance"*, explicitly stating that formal calibration (reliability diagrams, calibration slope/intercept, Brier score) was **not** evaluated in Stage 04 and should not be assumed (especially under `class_weight="balanced"`).
3. **Class-weight comparison reframing (`04A`, `04C`, `04E`):** Stopped calling `stage04_class_imbalance_comparison.csv` a *"controlled study"* or attributing differences solely to `class_weight`. Renamed sections, chart `04A_class_weight_comparison.png`, legends, and interpretations to **"Best Tuned Configuration per Class-Weight Option"**, explicitly noting that other hyperparameters also varied (`solver` for Logistic Regression; `min_samples_leaf` for Entropy Decision Tree).

### Medium Priority
4. **Exploratory validation threshold analysis (`04E` Section F & Charts 19–20):** Strengthened warnings explaining selection optimism when reading validation-set peak F1 values, stated explicitly that the SVM margin sweep is restricted to **`[-2.0, +2.0]`** (not necessarily a global maximum), highlighted separate score scales (`[0, 1]` vs. unbounded margin), reaffirmed no final threshold is chosen in Stage 04, and stated that future threshold selection must use training-only grouped CV or a dedicated calibration/threshold split — never the test set.
5. **Scientific interpretation & causal restraint (`04A`–`04E`):**
   - **GaussianNB (`04B`):** Reframed non-Gaussian feature distributions as a plausible, untested hypothesis consistent with lower validation AP rather than a proven cause.
   - **BernoulliNB & MultinomialNB (`04B`):** Replaced *"decisively outperform"* with split-specific AP comparisons (`87.30%` / `87.36%` vs. `83.75%`) noting no confidence intervals or significance tests were run.
   - **Close top-3 rankings (`04A`, `04D`, `04E`):** Noted that `SVM (RBF)` (`89.85%`), `Logistic Regression` (`89.26%`), and `SVM (Linear)` (`89.20%`) sit within `0.59–0.65 pp` on a single 48-match validation split and require match-group uncertainty intervals or group-aware resampling to assess ranking stability.
   - **Decision Tree feature importance (`04C`, `04E`):** Explicitly framed impurity-based `feature_importances_` as descriptive split-use summaries, not causal rankings, noting potential bias toward continuous/high-cardinality features and instability under feature correlation.
   - **Logistic Regression coefficients & objective (`04A`, `04E`):** Framed standardized coefficients as conditional model associations (not causal effects or standalone importance) and labeled the written regularized cross-entropy formula as conceptual.
   - **BernoulliNB binarization (`04B`):** Clarified that `Binarizer(threshold=0.0)` runs *after* `StandardScaler()`, so threshold `0.0` corresponds to each retained feature's **training mean**, not raw feature value zero.
   - **`LinearSVC` vs. `SVC` (`04D`, `04E`):** Clarified that `LinearSVC` (`liblinear`, squared-hinge default) and `SVC` (`libsvm`, hinge + kernel Gram matrix) differ in optimization formulation and implementation, so their comparison is not a strictly controlled kernel-only study. Added a concise estimator/kernel quick-reference table in `04D`.
   - **Player-level labels & binary scope (`04A`–`04E`):** Reinforced the player-level label caveat prominently in all five notebooks, softened causal claims about individual False Negatives, and removed speculative cheat-subtype wording (keeping analysis strictly binary).

### Low Priority
6. **Metric terminology (`04A`–`04E`):** Standardized prose, tables, and chart labels to **Average Precision (`AP`; computed by `average_precision_score`, used as the primary PR-summary metric)** and clarified it is not necessarily identical to trapezoidal PR-curve integration, while noting archival CSV/JSON column headers remain `Val PR-AUC` / `CV PR-AUC`.
7. **Visualization & rerun caveats (`04A`–`04E`):** Explicitly noted truncated bar/curve axes (`40%`, `42%`, `48%`, `50%`, `58%`, `60%`, `62%`, `70%`, `78%`), percentile clipping (`1st–99th`) on SVM margin histograms (`04D`), truncated top-3-level tree diagrams (`04C`), dense 2×5 vs. clearer standalone confusion matrices (`04E`), `04E`'s framing as a synthesis/tradeoffs presentation assignment, and the fact that rerunning notebook cells overwrites PNG figures under `reports/figures/stage04/`.

---

## 4. Findings Intentionally Left as Documented Limitations (Deferred to Stage 05+)

Because this correction pass strictly prohibits retraining, new experiments, or modifying existing metric/data artifacts, the following audit suggestions are intentionally documented as Stage 04 limitations rather than executed here:

- **Physical validation-only Parquet I/O isolation:** Cannot be guaranteed without rewriting `cdata_window_features.parquet` (all 30 row groups interleave splits).
- **Formal probability calibration evaluation** (reliability diagrams, Brier score, calibration slope/intercept on a held-out calibration split).
- **Isolated `class_weight`-only ablation** holding all other hyperparameters strictly fixed (`solver`, `min_samples_leaf`, etc.).
- **Match-group bootstrap confidence intervals / repeated grouped resampling** for close top-3 validation rankings.
- **Per-feature normality diagnostics** to empirically test the GaussianNB distribution-mismatch hypothesis.
- **Final model & threshold selection and unbiased test-set evaluation** (reserved strictly for **Stage 05**).
