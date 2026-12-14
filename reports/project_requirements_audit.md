# Comprehensive Machine Learning Project Requirements Audit

**Project:** CS2 Cheat Detection — Binary Classification Project  
**Authoritative Reference:** `Requirements.pdf` (Helwan National University – Faculty of Computers and Information Technology, Academic Year 2026/2027, Fall Semester / 1st Term — *Machine Learning Course Project Requirements*)  
**Audit Date:** 14 December 2026  
**Audit Mode:** Strictly read-only technical inspection and evidence verification (no code, notebooks, data, models, figures, or existing reports were modified; no experiments or searches were executed).

---

## 1. Executive Summary

This report audits the **CS2 Cheat Detection** project across Stages 01–05 against every mandatory and bonus requirement in `Requirements.pdf`. All findings below are grounded in direct inspection of project notebooks, `src/data/build_manifest.py`, saved `.joblib` pipelines, CSV/JSON metrics artifacts, processed Parquet metadata, and raw dataset directory counts.

### Overall Technical Readiness
The project demonstrates **strong technical and methodological rigor** across its completed core pipeline:
- **Dataset selection (`3 pts`)**: **Completed.** Uses a genuinely large, messy, real-world Counter-Strike 2 gameplay dataset (`218,260` raw Parquet files on disk; `90,707` original non-augmented 256-tick kill windows totaling `3.44 GB`, from which `29,597` two-class `cdata` windows across `317` match groups form the modeling cohort).
- **Data cleaning & preprocessing (`6 pts`)**: **Substantially Completed (with minor caveats on class imbalance).** Missing values, duplicates, infinite values, constant features, categorical encoding necessity, outlier retention, leakage-free per-window feature engineering (`233` features), match-grouped splitting, and train-only pipeline scaling (`StandardScaler`, `MinMaxScaler`, `Binarizer`, `VarianceThreshold`) are all directly verified. Class imbalance (`64.87%` cheater in training) is measured and handled via `class_weight="balanced"` (selected by CV for 6 of 7 supporting models), though no resampling ablation or strictly isolated `class_weight`-only comparison was performed.
- **Model training & best-model selection (`6 pts`)**: **Partially Verified / Conditionally Completed.** Ten distinct model configurations across four classical families (Logistic Regression, 3 Naive Bayes variants, 2 Decision Tree criteria, and 4 SVM kernels) were trained, saved, reload-verified, and compared on validation data, with RBF SVM (`models/svm_rbf_pipeline.joblib`) justified as the #1 model on primary validation Average Precision (`0.8985`) and all aggregate metrics. However, full coverage of *every* classification model studied in the course is **Not independently verified** because the official course syllabus/lecture archive (`Machine-Learning-Sections-2026.zip`) is absent from this workspace.
- **GridSearchCV / hyperparameter tuning (`3 pts`)**: **Completed.** Genuine `sklearn.model_selection.GridSearchCV` with 5-fold `StratifiedGroupKFold` (`scoring="average_precision"`) was actually executed across **all 10 models** (`145` candidates, `725` CV fits, `~64.4 min` total compute) in `notebooks/04_Model_Training_and_Tuning.ipynb`.
- **Evaluation metrics (`3 pts`)**: **Completed.** All five official classification metrics (`Accuracy`, `Precision`, `Recall`, `F1-Score`, `ROC-AUC`) plus Confusion Matrix, Classification Report, Average Precision (`AP`), Balanced Accuracy, Specificity (`TNR`), ROC Curve, PR Curve, and match-group error analysis are directly verified and mathematically consistent (`0.000000` arithmetic error on Stage 05 test metrics; `<= 0.000049` rounding-only difference on Stage 04 validation metrics).

### Most Important Remaining Gaps
1. **Unverified full syllabus model coverage (High academic impact):** Confirm against course lectures whether any additional classification model studied in class (e.g., K-Nearest Neighbors, Perceptron, or other classifiers) was omitted.
2. **Bonus requirements not yet implemented (`+5 pts` available):**
   - **Newer Model Versions (`+3 pts`)**: **Pending — Not Yet Provided or Audited** (no upgraded/ensemble/boosted model exists in the repository yet).
   - **Simple App / GUI (`+2 pts`)**: **Not Completed** (no Streamlit, Gradio, Flask, Tkinter, or other UI exists).
3. **Documentation & minor scientific completeness gaps (Low–Medium impact):**
   - `README.md` is severely outdated (still states *"Dataset processing, feature engineering, model implementation, and experiments have not started yet"* and *"requirements.txt (currently empty)"*).
   - The planned `ncdata` (`61,110` legitimate windows) source-shift false-positive diagnostic was deferred across Stages 01–04E and never executed in Stage 05.
   - `notebooks/04_Model_Training_and_Tuning.ipynb` retains legacy wording (*"Test split untouched"*, *"controlled comparison"* for class weighting) that was corrected in `04A`–`04E` (`reports/stage04_audit_corrections.md`) and Stage 05.
   - `src/data/eda.py` referenced in `notebooks/01_Exploratory_Data_Analysis.ipynb` (Cell 0) is not present in `src/data/`.

---

## 2. Official Requirements Checklist

| Requirement (Official `Requirements.pdf` Term) | Max Points | Status | Primary Evidence | Remaining Gaps |
|---|---:|---|---|---|
| **1. GitHub teamwork** *(every member contributes: commits, branches, PRs)* | 3 | **User-confirmed** *(Pending any requested documentary verification)* | Confirmed by project owner outside this technical audit. | Documentary verification if requested by instructor; not audited here. |
| **2. Dataset selection** *(large, real-world, messy)* | 3 | **Completed** | Raw disk root (`218,260` files), `src/data/build_manifest.py`, `data/interim/dataset_manifest.csv` (`90,707` orig windows, `3.44 GB`), `notebooks/01`–`03`. | Minor: `README.md` outdated; planned `ncdata` diagnostic not yet executed. |
| **3. Data cleaning & pre-processing** *(missing values, duplicates, outliers, imbalance, encoding, scaling)* | 6 | **Partially Completed** *(5 of 6 sub-areas Completed / Verified Unnecessary; Imbalance Partially Completed)* | `notebooks/01`–`04`, `data/processed/cdata_window_features.parquet`, all 10 `models/*.joblib` pipelines (`n_samples_seen_=20,176`, `VarianceThreshold` `233→229`). | No resampling ablation; `stage04_class_imbalance_comparison.csv` is tuned-config comparison (not isolated `class_weight` ablation); `RobustScaler`/outlier-sensitivity not tested; NB variants not class-balanced. |
| **4. Training all studied models for the problem type & justified best-model choice** | 6 | **Not independently verified** *(10 models across 4 families Completed; full syllabus list unverified)* | `notebooks/04_Model_Training_and_Tuning.ipynb`, `04A`–`04E`, 10 `models/*.joblib`, `reports/metrics/stage04_validation_comparison.csv`, `notebooks/05_Final_Model_Evaluation.ipynb`. | Course syllabus / `Machine-Learning-Sections-2026.zip` absent from workspace — cannot verify whether all studied classifiers (e.g., KNN) were included. Formal winner freeze occurs at Stage 05 intro rather than Stage 04E conclusion; no match-group uncertainty CIs on tight top-3 AP gap (`0.59 pp`). |
| **5. GridSearchCV / hyperparameter tuning** | 3 | **Completed** | `notebooks/04_Model_Training_and_Tuning.ipynb` (Cells 2, 13, 15, 17, 19, 23–26), `reports/metrics/stage04_experiment_metadata.json` (`145` candidates, `725` CV fits). | Several SVM/NB optima hit grid boundaries (`C=5.0`, `gamma=0.001`, `alpha=5.0`/`0.01`); full `cv_results_` tables not saved to disk; minor DT Entropy `min_samples_split` tie-break (`20` vs `50`) between CSVs. |
| **6. Evaluation using the right metrics** | 3 | **Completed** | `notebooks/04`, `04A`–`04E`, `05_Final_Model_Evaluation.ipynb`, `reports/metrics/stage04_*`, `reports/metrics/stage05/*`, 48 Stage 04 + 5 Stage 05 PNGs. | No match-group bootstrap CIs; uncalibrated SVM margins (`decision_function`); `ncdata` shift diagnostic unexecuted; `04` Cell 35 still says "Test split untouched". |
| **7. Individual discussion** | 6 | **Deferred** *(Outside the scope of this technical audit)* | Confirmed deferred by project owner. | Individual discussion preparation to be handled later. |
| **Core Total** | **30** | **4 Completed / 1 Partially Completed or Unverified / 1 User-confirmed / 1 Deferred** | See Sections 3–10 below. | Confirm syllabus model coverage; update `README.md`; optionally strengthen class-imbalance / `ncdata` evidence. |
| **B1. Newer model versions (Bonus)** | +3 | **Pending — Not Yet Provided or Audited** *(Currently Not Completed)* | Repo search confirms zero ensemble/boosted/upgraded models in `notebooks/`, `src/`, `models/`, or `reports/`. | Additional bonus model planned by project owner has not yet been provided or audited. |
| **B2. Simple App / GUI (Bonus)** | +2 | **Not Completed** | Repo search confirms zero Streamlit, Gradio, Flask, FastAPI, Tkinter, or UI code; `requirements.txt` contains no UI libraries. | Build a working interface loading `models/svm_rbf_pipeline.joblib` and producing predictions from valid inputs. |

---

## 3. Dataset Selection Audit (3 Points)

**Verdict:** **Completed**  
**Official Requirement (`Requirements.pdf`, p. 1–2):** *"Pick a large real-world dataset (not a tiny toy table) that is messy enough to need cleaning and preparation."*

### Directly Verified Dataset Facts

| Audit Question | Verified Finding | Evidence Source |
|---|---|---|
| **Real-world vs. toy dataset** | **Real-world.** Counter-Strike 2 match demo telemetry (`CS2CD — context_windows_256`), capturing 256-tick kill-centered combat windows (including 32 post-kill ticks). | `src/data/build_manifest.py`, `notebooks/01_Exploratory_Data_Analysis.ipynb` (Cell 0), `notebooks/04_Model_Training_and_Tuning.ipynb` (Cell 36). |
| **Raw disk volume & total files** | **`218,260` total Parquet files** on disk (`73,692` in `cheater/`, `144,568` in `not_cheater/`), comprising **`90,707` original** + **`127,553` augmented** files (`0` unmatched filenames). | Direct read-only scan of `D:\UNI\Fifth Semester\ML\dataset\context_windows_256\context_windows_256` & `src/data/build_manifest.py`. |
| **Original non-augmented manifest** | **`90,707` original windows** (`3.44 GB` total raw Parquet size) across **`794` unique match groups** (`group_id = {src}_{match_id}`). Each file is `256 ticks × 44 float32 features = 11,264` values (`1,021,723,648` raw values total). | `data/interim/dataset_manifest.csv`, `notebooks/01` (Cell 5), `notebooks/02` (Cells 4–5). |
| **Excluded augmented variants** | **`127,553` files excluded** proactively to prevent augmentation leakage: `cdata/cheater` `aug0` (`18,423`), `aug1` (`18,423`), `aug2` (`18,423`); `cdata/not_cheater` `aug0` (`11,174`); `ncdata/not_cheater` `aug0` (`61,110`). | Direct filename audit of raw dataset root; `src/data/build_manifest.py` (lines 51–65, 201–206). |
| **Full manifest class distribution** | `not_cheater (0)`: **`72,284` (`79.69%`)**; `cheater (1)`: **`18,423` (`20.31%`)**. | `data/interim/dataset_manifest.csv`, `notebooks/02` (Cell 5). |
| **Data sources (`src`)** | Two distinct demo collections: **`cdata`** (`29,597` windows, `1.12 GB`, `32.63%` of manifest, `317` match groups) and **`ncdata`** (`61,110` windows, `2.31 GB`, `67.37%` of manifest, `477` match groups). | `data/interim/dataset_manifest.csv`, `notebooks/01` (Cell 5), `notebooks/02` (Cells 5, 8). |
| **Primary modeling cohort (`cdata`) class distribution** | `cheater (1)`: **`18,423` (`62.25%`)** across `316` groups; `not_cheater (0)`: **`11,174` (`37.75%`)** across `279` groups. Match composition: **`278` mixed-class groups**, **`38` cheater-only**, **`1` not_cheater-only** (`cdata_file_171`). | `data/interim/dataset_manifest.csv`, `notebooks/02` (Cells 5, 8). |
| **Diagnostic cohort (`ncdata`) class distribution** | `not_cheater (0)`: **`61,110` (`100.00%`)** across `477` match groups; `cheater (1)`: **`0` (`0.00%`)**. | `data/interim/dataset_manifest.csv`, `notebooks/02` (Cells 5, 8). |
| **Engineered modeling table** | `data/processed/cdata_window_features.parquet`: **`29,597` rows × `242` columns** (`233` `float32` predictive features + `9` metadata/target/split columns), `23.27 MB` Snappy Parquet (`30` row groups). | `notebooks/03_Feature_Engineering.ipynb` (Cells 16, 18), direct `pyarrow.parquet` inspection. |

### What Makes the Dataset Challenging ("Messy Enough to Need Cleaning and Preparation")
- **Non-tabular multi-file time-series raw layout:** Requires manifest indexing (`src/data/build_manifest.py`) and leak-free sequence-to-tabular feature engineering (`256 × 44 = 11,264` values/window → `233` window features) before classical ML classifiers can operate on it.
- **Severe source confounding (`cdata` vs. `ncdata`):** Mixing `ncdata` (100% `not_cheater`) with `cdata` would allow classifiers to exploit collection artifacts rather than cheating behavior.
- **Match-level clustering and cross-source filename collisions:** Both `cdata` and `ncdata` number demos from `file_0`, requiring composite `group_id = {src}_{match_id}`. Inside `cdata`, `278/317` matches contain both cheaters and legitimate players in the same physical match, making random window-level splits invalid due to severe match leakage.
- **Pre-existing augmented files (`127,553`):** Naive loading of all Parquet files in the class folders would leak augmented copies of the same kill events across splits.
- **Weak player-level labels & match-local player slots:** Labels apply at the player level (`label = 1` does not guarantee active cheating in every single kill window), and `Player_1`–`Player_10` are match-local rather than persistent Steam IDs.
- **Heterogeneous feature scales, heavy tails, sparsity, and zero-variance columns:** Features span angular deltas (`~1e-3`) and OLS slopes (`~1e-4`) up to shot counts (`53.0`); `28/233` engineered features are `>= 95%` zeros, and `4` are strictly constant across `cdata`.

### Appropriateness for Binary Classification & Justification of `cdata` / `ncdata` Separation
- **Binary classification appropriateness:** Directly verified and well-formulated (`1 = cheater`, `0 = not_cheater`), with explicit scope exclusion of cheat-subtype classification (`Aimbot` vs. `Movement Hack`) because filenames and labels do not encode cheat subtypes (`src/data/build_manifest.py` line 565, `01` Cell 0, `05` Cell 21).
- **Scientific justification of `cdata` vs. `ncdata`:** Sound and well-documented (`01` Cell 6, `02` Cell 7, `03` Cell 3). Excluding `ncdata` from the primary train/val/test split prevents source-shortcut learning, and `ncdata` cannot support standalone two-class metrics (precision, recall, F1, ROC-AUC, AP) because it has zero positive samples.
- **Documented limitations:** Thoroughly documented across `01` Cell 32, `02` Cell 22, `03` Cell 25, `04` Cell 36, `04E` Cell 47, and `05` Cell 21 (weak player-level labels, match-local player IDs, validation class-rate shift, circular yaw wrap-around, post-kill 32 ticks / non-real-time framing, `cdata`-only scope).
- **Minor gaps noted:**
  1. `ncdata` was repeatedly reserved as a future source-shift false-positive diagnostic, but **was never actually evaluated in Stage 05** (acknowledged in `05` Cell 21).
  2. `README.md` still states that dataset processing and experiments have not started, and `notebooks/01_Exploratory_Data_Analysis.ipynb` (Cell 0) references `src/data/eda.py`, which does not exist in `src/data/`.

---

## 4. Data Cleaning & Preprocessing Audit (6 Points)

**Overall Verdict:** **Partially Completed** *(5 of 7 audited sub-requirements Completed or Checked & Verified Unnecessary; Class Imbalance Partially Completed with documented caveats)*  
**Official Requirement (`Requirements.pdf`, p. 1–2):** *"Fix missing values, remove duplicate rows, and handle outliers; Balance uneven classes; Turn text/categories into numbers (encoding) and scale numbers so they are on a similar range (normalization or standardization); Fix any other problems specific to your dataset."*

### 4.1 Missing Values — **Checked & Found Unnecessary (Completed Verification)**
- **Checks performed:**
  - Full manifest (`90,707 × 10`): `0` missing cells (`notebooks/02`, Cell 4).
  - EDA stratified sample (`2,799` files × `256` ticks × `44` features = `31,527,936` entries): `0` nulls (`notebooks/01`, Cell 15).
  - Stage 02 sample (`40` `cdata` files = `450,560` entries): `0` `NaN`s (`notebooks/02`, Cell 12).
  - Full `cdata` cohort (`29,597` files × `256` × `44` = `333,380,608` raw values) and engineered dataset (`29,597 × 233` = `6,896,101` feature values + `9` metadata columns): **`0` missing values** (`notebooks/03`, Cells 13 & 16; re-verified in `04` Cell 9 and `05` Cell 6).
- **Action & justification:** No imputation was performed because zero missing values exist across the entire modeling cohort. Decision is fully justified. *(Note: raw Parquet contents of excluded `ncdata` were audited only on the 940-window EDA sample, not all 61,110 files.)*

### 4.2 Duplicate Rows — **Checked & Found Unnecessary + Proactive Augmented-File Exclusion (Completed)**
- **Checks performed:**
  - Full manifest (`90,707` rows): `0` exact duplicate rows, `0` duplicate filepaths (exact and case-insensitive), and `0` duplicate `(group_id, player_id, kill_id)` composite keys (`src/data/build_manifest.py` lines 311–399; `notebooks/02`, Cell 4).
  - Engineered dataset (`29,597` rows): `0` duplicate filepaths and `0` duplicate `(group_id, player_id, kill_id)` keys (`notebooks/03`, Cell 16).
  - **Crucial proactive cleaning:** `127,553` augmented near-duplicate Parquet variants (`_aug0`, `_aug1`, `_aug2`) were explicitly filtered out during manifest construction (`src/data/build_manifest.py` lines 201–206).
- **Action & justification:** Row deletion was unnecessary because `0` duplicate records exist in the original non-augmented cohort; excluding augmented duplicates prevents severe data leakage. *(Minor note: value-level exact duplication across the 233 engineered float columns was not separately checked, though each row corresponds to a unique kill event.)*

### 4.3 Outliers — **Identified, Retained, and Scientifically Justified (Completed)**
- **Identification method:** Standard **`1.5 × IQR` fence analysis** (`[Q1 - 1.5·IQR, Q3 + 1.5·IQR]`) applied across all `44` raw per-window feature means on the `2,799`-window EDA sample (`notebooks/01`, Cells 21–23).
- **Observed findings (`01` Cells 22–23):**
  - *Zero-IQR sparse/binary indicators* mechanically flagged whenever non-zero or above median: e.g., `attacker_weapon_pistol` (`652` / `23.29%`), `map_dust2` (`592`), `attacker_weapon_knife` (`589` / `21.04%`), `map_vertigo` (`564`), `attacker_kill` (`372` / `13.29%`).
  - *Heavy-tailed continuous behavioral features*: `victim_health` (`289`), `attacker_pitch` (`283` / `10.11%`), `attacker_pitch_head_delta` (`224` / `8.00%`), `attacker_pitch_delta` (`170` / `6.07%`), `attacker_yaw_delta` (`134` / `4.79%`).
- **Action & justification:** Outliers were **explicitly retained** without removal, clipping, or winsorization (`01` Cell 23, `02` Cells 0/11/21, `03` Cells 0/22). This is scientifically well-justified for cheat detection: extreme aim-velocity spikes, sudden flicks, and rare combat events (smoke kills, midair kills) represent candidate cheating signals rather than corrupt sensor readings.
- **Minor limitation noted:** Outlier magnitudes were not re-audited on the `233` engineered features, where `04` Cell 11 showed `StandardScaler`-transformed training values spanning **`-77.9652` to `+142.0387`**. Whether extreme standardized outliers affect linear or kernel models (compared to `RobustScaler` or monotonic transforms) was not experimentally tested.

### 4.4 Class Imbalance — **Partially Completed**
- **1. Measuring class imbalance (Completed):**
  - Full manifest: `72,284` `not_cheater` (`79.69%`) vs. `18,423` `cheater` (`20.31%`).
  - Primary cohort (`cdata`): `18,423` `cheater` (`62.25%`) vs. `11,174` `not_cheater` (`37.75%`), ratio `1.65 : 1`.
  - Match-grouped splits (`02` Cell 15, `03` Cell 4, `05` Cell 6):
    - `train`: `13,088` cheater (`64.87%`) vs. `7,088` not_cheater (`35.13%`), ratio `1.85 : 1`.
    - `val`: `2,231` cheater (`47.80%`) vs. `2,436` not_cheater (`52.20%`) — a `-14.44 pp` shift from `cdata` baseline caused by preserving intact match groups under fixed seed `42`.
    - `test`: `3,104` cheater (`65.29%`) vs. `1,650` not_cheater (`34.71%`).
- **2. Addressing class imbalance (Completed for cost-sensitive models; Not Applied via resampling or for Naive Bayes):**
  - `class_weight="balanced"` was included in the `GridSearchCV` search grid (`[None, "balanced"]`) for all 7 classifiers that support it (Logistic Regression, Decision Tree Gini/Entropy, LinearSVC, SVC Poly/RBF/Sigmoid) (`04` Cells 15, 19, 23–26).
  - Six of the 7 models selected `class_weight="balanced"` via 5-fold `StratifiedGroupKFold` Average Precision; only `decision_tree_gini` selected `class_weight=None`.
  - For Naive Bayes: `BernoulliNB` and `MultinomialNB` tuned `fit_prior=[True, False]` and both selected `fit_prior=True` (retaining training prior); `GaussianNB` did not tune `priors`.
  - **Resampling:** **No SMOTE, oversampling, or undersampling** was performed (`02` Cell 0, `03` Cell 0, `04` Cell 0). Given the moderate training imbalance (`1.85 : 1`) and strict match-group structure, avoiding naive cross-match synthetic oversampling (SMOTE) and relying on `class_weight="balanced"` + `StratifiedGroupKFold` + class-aware ranking metrics is methodologically appropriate for group-based splits.
- **3. Comparing class-weight configurations (Partially Completed — Confounded Design):**
  - `notebooks/04_Model_Training_and_Tuning.ipynb` (Cell 30) generated `reports/metrics/stage04_class_imbalance_comparison.csv`, comparing the best CV-selected configuration *within* `class_weight=None` vs. `class_weight="balanced"`.
  - **Audit caveat:** As also flagged in `stage04_independent_audit_report.md` and `reports/stage04_audit_corrections.md`, this is **not** a strictly controlled `class_weight`-only ablation because other hyperparameters simultaneously changed in two models (`Logistic Regression` changed `solver` from `newton-cholesky` to `lbfgs`; `Decision Tree Entropy` changed `min_samples_leaf` from `10` to `25`). While `04A`/`04C`/`04E` corrected their framing, archival notebook `04` (Cell 29–30) still labels it a *"Controlled Class Imbalance Investigation"*.
- **Why Partially Completed:** Imbalance was accurately measured and appropriately mitigated via `class_weight="balanced"` for 6 of 10 models (including the final RBF SVM), but no resampling comparison was tested, Naive Bayes variants used unbalanced priors, and the class-weight comparison was not isolated from other hyperparameter changes.

### 4.5 Encoding — **Checked & Found Unnecessary / Not Applicable (Completed Verification)**
- **Verification:** All `44` raw Parquet columns were verified across all `29,597` `cdata` files as numeric `float32` (`01` Cell 15, `02` Cell 10, `03` Cells 7 & 13). Categorical gameplay concepts — `15` `map_*` indicators, `7` `attacker_weapon_*` indicators, `5` discrete combat events, and `attacker_midair` — were already binary-encoded (`{0.0, 1.0}`) in the raw dataset.
- All `233` engineered predictive features are strictly `float32` (`03` Cell 16, `04` Cell 9). String/text columns (`filepath`, `class_name`, `src`, `group_id`, `match_id`, `player_id`, `kill_id`, `split`) are metadata/target identifiers strictly excluded from `X`.
- **Verdict:** No encoding transformation (`OneHotEncoder`, `LabelEncoder`, `OrdinalEncoder`) was required, and its omission is directly verified and justified.

### 4.6 Scaling / Normalization — **Completed**
Direct read-only inspection of all 10 serialized pipelines in `models/*.joblib` confirms:

| Model(s) | Pipeline Preprocessing Steps | `n_samples_seen_` (Scaler) | Appropriateness |
|---|---|---|---|
| `logistic_regression`, `gaussian_nb`, `svm_linear`, `svm_poly`, `svm_rbf`, `svm_sigmoid` (6 models) | `VarianceThreshold(0.0)` → `StandardScaler()` → `clf` | `20,176` (`X_train` only) | **Appropriate.** Required for L2 regularization, margin/kernel distances, and uniform `GaussianNB` `var_smoothing`. |
| `bernoulli_nb` (1 model) | `VarianceThreshold(0.0)` → `StandardScaler()` → `Binarizer(0.0)` → `BernoulliNB(binarize=None)` | `20,176` (`X_train` only) | **Appropriate.** Produces exact `{0, 1}` inputs while preserving all 27 non-constant original binary indicators (`04` Cell 11). |
| `multinomial_nb` (1 model) | `VarianceThreshold(0.0)` → `MinMaxScaler((0, 1), clip=True)` → `MultinomialNB()` | `20,176` (`X_train` only) | **Appropriate.** Enforces non-negativity across 32 signed features (train min `-1.5941`) and clips unseen out-of-range values cleanly. |
| `decision_tree_gini`, `decision_tree_entropy` (2 models) | `VarianceThreshold(0.0)` → `DecisionTreeClassifier` (Unscaled) | N/A (unscaled) | **Appropriate.** Tree splits are monotonic-scale invariant; unscaled thresholds preserve interpretability. |

- **Zero scaling leakage verified:** Every scaler lives inside a `scikit-learn` `Pipeline` fitted inside each CV training fold during `GridSearchCV` and refitted solely on `X_train` (`20,176` rows), never on `val`, `test`, or full `cdata` (`29,597` rows).

### 4.7 Dataset-Specific Preparation — **Completed**
- **Metadata exclusion:** `9` metadata/target/split columns (`filepath`, `label`, `class_name`, `src`, `group_id`, `match_id`, `player_id`, `kill_id`, `split`) strictly excluded from `233` predictive features (verified via automated assertions in `02`–`05` and directly on `pipeline.feature_names_in_` of all 10 `.joblib` models).
- **Feature validation, dtypes, and finiteness:** All `29,597` `cdata` Parquet files passed strict `256 × 44` `float32` validation, `0` `+inf`/`-inf` across `333,380,608` raw values and `6,896,101` engineered values, exact `{0, 1}` verification on all `28` binary indicators, and 100% within-window constancy verification on all `15` `map_*` indicators (`03` Cells 13 & 16).
- **Zero-variance filtering:** Four constant features (`attacker_pitch_delta__min`, `victim_health__min`, `attacker_kill__any_active`, `map_thera__is_active`) were documented in Stage 03 and removed strictly train-only inside every Stage 04 `Pipeline` via `VarianceThreshold(0.0)` (`233 → 229` active features, verified directly on all 10 `.joblib` files).
- **Split integrity & group leakage prevention:** Reproducible two-stage `GroupShuffleSplit` (`RANDOM_SEED = 42`, target `70/15/15`) on `group_id` yielding Train `20,176` (`221` groups, `68.17%`), Val `4,667` (`48` groups, `15.77%`), Test `4,754` (`48` groups, `16.06%`), with `0` pairwise group overlaps and `0` `ncdata` rows (`02` Cell 18, `03` Cell 16, `04` Cell 6, `05` Cell 6).
- **Feature engineering correctness:** Deterministic per-window aggregation (`16` continuous/ordinal × `12` stats + `5` binary events × `2` + `8` binary state/weapon × `2` + `15` maps × `1` = `233`), `12/12` assertions passed, zero cross-window leakage (`03` Cell 16).
- **Preservation of raw data:** Original raw dataset (`218,260` files) remains unmodified; SHA-256 checksum of `data/processed/cdata_window_features.parquet` (`64c7da666c1e16ea...`) matches Stage 05's recorded hash identically.
- **Minor documented caveats:** `attacker_yaw` linear statistics do not unwrap 0/360° circularity (`03` Cell 25); `cdata_window_features.parquet` stores `30` row groups with interleaved `train`/`val`/`test` rows (`reports/stage04_audit_corrections.md` Section 2).

---

## 5. Model Training & Best-Model Selection Audit (6 Points)

**Verdict:** **Not independently verified for full course-list coverage** *(10 models across 4 families: **Completed**; Best-model selection rationale: **Completed with caveats**)*  
**Official Requirement (`Requirements.pdf`, p. 1–2):** *"Run every model we studied for your problem type (for example, every classification model if you are doing classification), compare them, and choose the winner with a clear reason."*

### 5.1 Notebook Architecture Verified
- **`notebooks/04_Model_Training_and_Tuning.ipynb`** (`37` cells, `19/19` code cells executed, `0` errors): Sole training notebook; executed `GridSearchCV`, refitted all 10 pipelines on `X_train`, evaluated all 10 on `X_val`, and serialized all 10 artifacts to `models/*.joblib` plus `reports/metrics/stage04_*`.
- **`notebooks/04A_Logistic_Regression.ipynb`** (`8/8` code cells executed, `0` errors), **`04B_Naive_Bayes.ipynb`** (`8/8`), **`04C_Decision_Trees.ipynb`** (`9/9`), **`04D_Support_Vector_Machines.ipynb`** (`9/9`), and **`04E_Model_Comparison_and_Visualization.ipynb`** (`17/17`): Strictly **load-only** educational and diagnostic modules (`0` `.fit()` calls; `0` test evaluations) that reload `models/*.joblib`, cross-verify saved validation metrics, and produce `48` figures under `reports/figures/stage04/`.

### 5.2 Complete Inventory of Trained & Saved Models (Directly Verified)

All 10 configurations below were directly verified in `notebooks/04_Model_Training_and_Tuning.ipynb`, `reports/metrics/stage04_validation_comparison.csv`, `reports/metrics/stage04_experiment_metadata.json`, and `models/*.joblib`:

| Val AP Rank | Model Key & Artifact (`models/`) | Family & Estimator | Trained & Saved? | Size (KB) | 5-Fold CV AP (Mean ± Std) | Val AP (`PR-AUC`) | Val ROC-AUC | Val Acc | Val Bal Acc | Val Prec | Val Rec | Val F1 | Role & Task Appropriateness |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **1** | `svm_rbf` (`svm_rbf_pipeline.joblib`) | SVM — `SVC(kernel="rbf")` | Yes / Yes | 7,137.7 | `0.9268 ± 0.0060` | **0.8985** | **0.8752** | **0.8149** | **0.8101** | 0.8873 | 0.7019 | **0.7838** | **Selected final model.** Nonlinear RBF kernel appropriate for complex standardized telemetry (`9,879` SVs). |
| **2** | `logistic_regression` (`logistic_regression_pipeline.joblib`) | Logistic Regression — `LogisticRegression` (L2) | Yes / Yes | 8.5 | `0.9218 ± 0.0069` | 0.8926 | 0.8669 | 0.8001 | 0.7968 | 0.8377 | 0.7216 | 0.7753 | Strong, fast, lightweight linear probabilistic baseline (`0.59 pp` behind #1). Appropriate. |
| **3** | `svm_linear` (`svm_linear_pipeline.joblib`) | SVM — `LinearSVC` | Yes / Yes | 9.3 | `0.9216 ± 0.0071` | 0.8920 | 0.8668 | 0.8024 | 0.7987 | 0.8494 | 0.7131 | 0.7753 | Fast linear max-margin baseline (`liblinear`, justified by $O(n)$ vs `SVC(linear)` timing benchmark). Appropriate. |
| **4** | `svm_sigmoid` (`svm_sigmoid_pipeline.joblib`) | SVM — `SVC(kernel="sigmoid")` | Yes / Yes | 7,350.3 | `0.9176 ± 0.0072` | 0.8817 | 0.8593 | 0.7952 | 0.7908 | 0.8524 | 0.6912 | 0.7634 | Sigmoid-kernel SVM comparison (`10,242` SVs). Appropriate for kernel breadth. |
| **5** | `decision_tree_gini` (`decision_tree_gini_pipeline.joblib`) | Decision Tree — `DecisionTreeClassifier(criterion="gini")` | Yes / Yes | 10.9 | `0.9102 ± 0.0079` | 0.8765 | 0.8654 | 0.7892 | 0.7895 | 0.7698 | **0.7974** | 0.7834 | Interpretable unscaled tree baseline (depth `8`, `100` leaves); highest validation Recall. Appropriate. |
| **6** | `decision_tree_entropy` (`decision_tree_entropy_pipeline.joblib`) | Decision Tree — `DecisionTreeClassifier(criterion="entropy")` | Yes / Yes | 7.9 | `0.9083 ± 0.0065` | 0.8753 | 0.8642 | 0.8020 | 0.7958 | 0.9051 | 0.6544 | 0.7596 | Interpretable unscaled tree baseline (depth `6`, `45` leaves); very high Precision (`90.51%`). Appropriate. |
| **7** | `multinomial_nb` (`multinomial_nb_pipeline.joblib`) | Naive Bayes — `MultinomialNB` | Yes / Yes | 12.6 | `0.9070 ± 0.0102` | 0.8736 | 0.8482 | 0.7767 | 0.7761 | 0.7694 | 0.7611 | 0.7652 | Generative baseline enabled via `MinMaxScaler(0..1, clip=True)`; explicitly framed as pseudo-frequency baseline (`04` Cell 10). |
| **8** | `bernoulli_nb` (`bernoulli_nb_pipeline.joblib`) | Naive Bayes — `BernoulliNB` | Yes / Yes | 12.2 | `0.9057 ± 0.0114` | 0.8730 | 0.8518 | 0.7881 | 0.7863 | 0.7986 | 0.7445 | 0.7706 | Binary-indicator generative baseline via `StandardScaler` → `Binarizer(0.0)`. Appropriately qualified (`04B`). |
| **9** | `svm_poly` (`svm_poly_pipeline.joblib`) | SVM — `SVC(kernel="poly")` | Yes / Yes | 9,229.8 | `0.9107 ± 0.0075` | 0.8710 | 0.8501 | 0.7967 | 0.7927 | 0.8457 | 0.7028 | 0.7677 | Polynomial-kernel SVM comparison (`degree=3`, `12,786` SVs). Appropriate. |
| **10** | `gaussian_nb` (`gaussian_nb_pipeline.joblib`) | Naive Bayes — `GaussianNB` | Yes / Yes | 10.9 | `0.8782 ± 0.0137` | 0.8375 | 0.8237 | 0.7684 | 0.7601 | **0.9119** | 0.5706 | 0.7020 | Continuous generative baseline; highest Precision (`91.19%`) but lowest Recall (`57.06%`) & AP. Appropriate. |

### 5.3 Coverage of "All Studied Models" — **Not Independently Verified**
- **Evidence limitation:** No official course syllabus or lecture archive is present inside `d:\UNI\Fifth Semester\ML\Project`. The file `stage04_independent_audit_report.md` (line 126) references an external archive (`Machine-Learning-Sections-2026.zip`) containing Sections 1–9, specifically citing Section 5 (Logistic Regression), Section 6 (Naive Bayes), Section 7 (Decision Trees & pruning), and Section 9 (SVMs).
- **What cannot be verified:** Sections 1–4 and Section 8 of that archive are not enumerated in this workspace, so it is impossible to independently verify whether another supervised classification model studied in the course (for example, **K-Nearest Neighbors (KNN)**, **Linear Discriminant Analysis**, **Perceptron / Neural Networks**, or basic **Random Forest / Ensemble** lectures) was covered and omitted.
- **Classification:** Full coverage of *"every model we studied for your problem type"* is formally classified as **Not independently verified** until the team cross-checks the 4 trained families against the complete course lecture list.

### 5.4 Best-Model Selection Rationale — **Completed (With Documented Caveats)**
- **Selection justification:** `svm_rbf` (`C=5.0`, `gamma=0.001`, `class_weight="balanced"`) ranked **#1 out of 10** on the pre-specified primary validation metric (**Val AP = `0.8985`**), **#1** on 5-fold grouped CV AP (**`0.9268 ± 0.0060`**), and simultaneously led **Val ROC-AUC (`0.8752`)**, **Val Accuracy (`0.8149`)**, **Val Balanced Accuracy (`0.8101`)**, and **Val F1 (`0.7838`)**, while maintaining high Precision (`0.8873`, only `199` FPs out of `2,436` legitimate validation windows).
- **Acknowledgement of limitations:** Both `notebooks/04E_Model_Comparison_and_Visualization.ipynb` (Section G) and `notebooks/05_Final_Model_Evaluation.ipynb` (Sections 2 & 9) transparently acknowledge:
  1. The narrow validation AP margin (`0.59–0.65 pp`) over `Logistic Regression` (`0.8926`) and `LinearSVC` (`0.8920`) on a single 48-match validation split without match-group bootstrap confidence intervals.
  2. Substantially higher computational cost and model size (`7.1 MB`, `9,879` support vectors, `45.9s` refit, `23.8 min` CV search, `24.3s` test inference) vs. `Logistic Regression` (`8.5 KB`, `1.2s` refit).
  3. Uncalibrated signed decision margins (`decision_function`, `probability=False`).
- **Governance integrity:** Only the frozen `svm_rbf` pipeline was evaluated on the test set; **zero competing models** were evaluated on test data (`notebooks/05_Final_Model_Evaluation.ipynb` Cell 0, Cell 2, Cell 8).
- **Minor procedural discontinuity:** `04E` Cell 47 explicitly concluded *"No final winning model or deployment threshold is declared in Stage 04"*, whereas `05` Cell 1 immediately opens with *"Selection Outcome (Frozen): Selected Model: RBF Support Vector Machine."* Adding a brief final selection sign-off note linking Stage 04E to Stage 05 would tighten the narrative, though the underlying validation evidence is completely consistent.

---

## 6. GridSearchCV & Hyperparameter Tuning Audit (3 Points)

**Verdict:** **Completed**  
**Official Requirement (`Requirements.pdf`, p. 1–2):** *"Tune Settings: Use GridSearchCV to test different model settings and improve results."*

### 6.1 Direct Verification of Actual `GridSearchCV` Execution
- **Exact implementation:** `sklearn.model_selection.GridSearchCV` is imported in `notebooks/04_Model_Training_and_Tuning.ipynb` (Cell 2, `exec=1`) and wrapped in `run_grouped_grid_search()` (Cell 13, `exec=6`) with:
  - **Cross-validation strategy:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` using `groups=groups_train` (`20,176` training samples across `221` match groups; verified `0` group overlap across all 5 folds; fold validation cheater shares `64.72%`–`65.03%`).
  - **Scoring metric:** `scoring="average_precision"` (Average Precision / PR-AUC).
  - **Refit & error handling:** `refit=True`, `error_score="raise"`.
  - **Leakage prevention:** Every estimator passed to `GridSearchCV` is a complete `scikit-learn` `Pipeline` (`VarianceThreshold` + scaler/binarizer + classifier), ensuring zero preprocessing leakage across folds.
- **Execution confirmed:** All 10 `GridSearchCV` calls were actually executed (`exec=7, 8, 9, 11, 12, 13, 14`, `0` errors), evaluating **`145` total hyperparameter candidates (`725` CV fits)** in **`3,864.19 seconds` (`64.4 minutes`)**. No `RandomizedSearchCV` or manual-only substitute was used; this is genuine, exhaustive `GridSearchCV`. *(Notebooks `04A`–`04E` intentionally do not run `GridSearchCV` because they are load-only analysis modules.)*

### 6.2 Per-Model `GridSearchCV` Audit Table

| Model Key | Notebook Location (`04`) | Estimator (inside `Pipeline`) | Search Space (`param_grid`) | Candidates / CV Fits | Best Parameters | Best 5-Fold CV AP | Search Time (s) | Saved? |
|---|---|---|---|---:|---|---:|---:|---|
| `logistic_regression` | Cell 15 (`exec=7`) | `LogisticRegression(max_iter=1000, random_state=42)` | `C`: `[0.01, 0.1, 1.0, 10.0]`; `solver`: `['lbfgs', 'newton-cholesky']`; `class_weight`: `[None, 'balanced']` | 16 / 80 | `C=0.1`, `class_weight='balanced'`, `solver='lbfgs'` | `0.9218 ± 0.0069` | 33.92 | Best pipeline + JSON/CSV |
| `gaussian_nb` | Cell 17 (`exec=8`) | `GaussianNB()` | `var_smoothing`: `[1e-9, 1e-7, 1e-5, 1e-3, 1e-1]` | 5 / 25 | `var_smoothing=1e-05` | `0.8782 ± 0.0137` | 5.16 | Best pipeline + JSON/CSV |
| `bernoulli_nb` | Cell 17 (`exec=8`) | `BernoulliNB(binarize=None)` | `alpha`: `[0.01, 0.1, 0.5, 1.0, 2.0, 5.0]`; `fit_prior`: `[True, False]` | 12 / 60 | `alpha=0.01`, `fit_prior=True` | `0.9057 ± 0.0114` | 13.76 | Best pipeline + JSON/CSV |
| `multinomial_nb` | Cell 17 (`exec=8`) | `MultinomialNB()` | `alpha`: `[0.01, 0.1, 0.5, 1.0, 2.0, 5.0]`; `fit_prior`: `[True, False]` | 12 / 60 | `alpha=5.0`, `fit_prior=True` | `0.9070 ± 0.0102` | 9.41 | Best pipeline + JSON/CSV |
| `decision_tree_gini` | Cell 19 (`exec=9`) | `DecisionTreeClassifier(criterion='gini', random_state=42)` | `max_depth`: `[4, 6, 8, 12]`; `min_samples_split`: `[20, 50]`; `min_samples_leaf`: `[10, 25]`; `class_weight`: `[None, 'balanced']` | 32 / 160 | `class_weight=None`, `max_depth=8`, `min_samples_leaf=10`, `min_samples_split=50` | `0.9102 ± 0.0079` | 91.20 | Best pipeline + JSON/CSV |
| `decision_tree_entropy` | Cell 19 (`exec=9`) | `DecisionTreeClassifier(criterion='entropy', random_state=42)` | Same 32-candidate grid as Gini | 32 / 160 | `class_weight='balanced'`, `max_depth=6`, `min_samples_leaf=25`, `min_samples_split=20`* | `0.9083 ± 0.0065` | 162.79 | Best pipeline + JSON/CSV |
| `svm_linear` | Cell 23 (`exec=11`) | `LinearSVC(max_iter=5000, random_state=42)` | `C`: `[0.001, 0.01, 0.1, 1.0]`; `class_weight`: `[None, 'balanced']` | 8 / 40 | `C=0.01`, `class_weight='balanced'` | `0.9216 ± 0.0071` | 172.23 | Best pipeline + JSON/CSV |
| `svm_poly` | Cell 24 (`exec=12`) | `SVC(kernel='poly', gamma='scale', cache_size=500, random_state=42)` | `degree`: `[2, 3]`; `C`: `[0.5, 1.0]`; `class_weight`: `[None, 'balanced']` | 8 / 40 | `C=0.5`, `class_weight='balanced'`, `degree=3` | `0.9107 ± 0.0075` | 1,167.67 | Best pipeline + JSON/CSV |
| `svm_rbf` | Cell 25 (`exec=13`) | `SVC(kernel='rbf', cache_size=500, random_state=42)` | `C`: `[0.5, 1.0, 5.0]`; `gamma`: `['scale', 0.001]`; `class_weight`: `[None, 'balanced']` | 12 / 60 | `C=5.0`, `class_weight='balanced'`, `gamma=0.001` | `0.9268 ± 0.0060` | 1,430.93 | Best pipeline + JSON/CSV |
| `svm_sigmoid` | Cell 26 (`exec=14`) | `SVC(kernel='sigmoid', cache_size=500, random_state=42)` | `C`: `[0.1, 1.0]`; `gamma`: `['scale', 0.001]`; `class_weight`: `[None, 'balanced']` | 8 / 40 | `C=1.0`, `class_weight='balanced'`, `gamma=0.001` | `0.9176 ± 0.0072` | 947.12 | Best pipeline + JSON/CSV |

*\*Minor tie-break finding directly verified:* For `decision_tree_entropy` with `min_samples_leaf=25`, splitting any node mathematically requires at least `25 + 25 = 50` samples, so `min_samples_split=20` and `min_samples_split=50` produce identical trees and an exact CV tie (`0.9083`). `GridSearchCV` kept `20` (saved in `decision_tree_entropy_pipeline.joblib`, `stage04_validation_comparison.csv`, and `stage04_experiment_metadata.json`), whereas pandas' sort in Cell 30 placed `50` first in `stage04_class_imbalance_comparison.csv` (identical metrics).

### 6.3 Technical Caveats on Hyperparameter Search
1. **Boundary optima:** Several best hyperparameters landed on grid edges — notably the winning `svm_rbf` (`C=5.0` at upper edge; `gamma=0.001` at lower edge), `bernoulli_nb` (`alpha=0.01`), `multinomial_nb` (`alpha=5.0`), `svm_poly` (`C=0.5`, `degree=3`), and `svm_sigmoid` (`C=1.0`, `gamma=0.001`). Compact SVM grids were explicitly motivated by an empirical 20%-subset timing benchmark (`04` Cell 21), which is pragmatic and well-documented.
2. **Full `cv_results_` tables not persisted:** Only winning hyperparameters, candidate counts, best CV AP mean/std, search times, and the 14-row per-`class_weight` table were saved to disk (`reports/metrics/stage04_*`). Full candidate-by-candidate `cv_results_` tables are not exported as CSVs (only the top 6 Logistic Regression rows were printed in Cell 15).
3. **No baseline-vs-tuned delta table:** While `GridSearchCV` clearly tuned every model, the notebooks do not display a compact before-vs-after (default hyperparameters vs. tuned hyperparameters) CV gain table, which would further highlight the value of tuning during defense.

---

## 7. Evaluation Materials Audit (3 Points)

**Verdict:** **Completed**  
**Official Requirement (`Requirements.pdf`, p. 1–2):** *"Use the Right Scores (Metrics): Classification: Accuracy, Precision, Recall, F1-Score, ROC-AUC."*

### 7.1 Metric & Artifact Verification Matrix

| Evaluation Metric / Artifact | Stage 04 — 5-Fold Grouped CV (`train`, n=20,176) | Stage 04 — Validation Comparison (`val`, n=4,667; all 10 models) | Stage 05 — Final Test Evaluation (`test`, n=4,754; frozen RBF SVM only) | Verification Status |
|---|---|---|---|---|
| **Accuracy** *(Official)* | Not computed (AP primary) | Yes (`stage04_validation_comparison.csv`, `04E` Chart 02) | **Yes (`0.7684`)** (`stage05_test_metrics.json`, `05` Cell 10) | **Completed & Verified** |
| **Precision** *(Official)* | Not computed | Yes (`stage04_validation_comparison.csv`, `04E` Chart 01) | **Yes (`0.9053` pos / `0.6202` neg)** | **Completed & Verified** |
| **Recall** *(Official)* | Not computed | Yes (`stage04_validation_comparison.csv`, `04E` Chart 01) | **Yes (`0.7207` pos / `0.8582` neg)** | **Completed & Verified** |
| **F1-Score** *(Official)* | Not computed | Yes (`stage04_validation_comparison.csv`, `04E` Chart 01) | **Yes (`0.8025` pos / `0.7201` neg)** | **Completed & Verified** |
| **ROC-AUC** *(Official)* | Not computed | Yes (`stage04_validation_comparison.csv`, `04E` Chart 04) | **Yes (`0.8643`)** | **Completed & Verified** |
| **Average Precision (AP / PR-AUC)** | **Yes (all 10 models, mean ± std)** | **Yes (primary ranking metric; `04E` Chart 05)** | **Yes (`0.9332` vs `0.6529` baseline)** | **Completed & Verified** |
| **Balanced Accuracy** | Not computed | Yes (`stage04_validation_comparison.csv`, `04E` Chart 03) | **Yes (`0.7894`)** | **Completed & Verified** |
| **Specificity (TNR)** | Not computed | Implicit in TN/(TN+FP) & row-% confusion matrices (`04`, `04A`–`04E`); explicit for RBF SVM in `05` Cell 10 (`0.9183`) | **Yes (`0.8582`, explicitly computed & saved)** | **Completed & Verified** |
| **Confusion Matrix** | Not computed | Yes — all 10 models in CSV/JSON + 2×5 grid + 10 standalone PNGs (`reports/figures/stage04/confusion_matrices/`) | **Yes (`TN=1,416, FP=234, FN=867, TP=2,237`)** + CSV + `stage05_01_confusion_matrix.png` | **Completed & Verified** |
| **Classification Report** | Not computed | Not printed as `classification_report()` text in Stage 04 (per-model class-1 metrics + CMs saved) | **Yes** — full `sklearn.metrics.classification_report` printed + saved (`stage05_test_classification_report.csv`, JSON, `stage05_04_classwise_performance.png`) | **Completed & Verified** |
| **ROC Curve** | Not computed | Yes — family plots (`04A`–`04D`) + all-10 overlay (`04E_07_roc_curves_all_models.png`) | **Yes** (`stage05_02_roc_curve.png`, operating point marked at margin `0.0`) | **Completed & Verified** |
| **Precision-Recall Curve** | Not computed | Yes — family plots (`04A`–`04D`) + all-10 overlay (`04E_08_pr_curves_all_models.png`) | **Yes** (`stage05_03_pr_curve.png`, prevalence baseline `0.6529` marked) | **Completed & Verified** |

### 7.2 Evaluation Protocol & Mathematical Consistency Checks (Directly Verified)
1. **Model selection isolated from test set:** Verified. `svm_rbf` was selected based on Stage 04 validation AP (`0.8985`, rank #1/10). Neither training, CV, hyperparameter search, nor model selection used test performance.
2. **Single-pass test evaluation using frozen saved pipeline:** Verified in `notebooks/05_Final_Model_Evaluation.ipynb` (Cells 4, 6, 8, 23). Recomputed SHA-256 checksums of `models/svm_rbf_pipeline.joblib` (`760a69e74eb73800...`) and `data/processed/cdata_window_features.parquet` (`64c7da666c1e16ea...`) match `reports/metrics/stage05/stage05_test_metrics.json` byte-for-byte.
3. **Consistent positive class:** Label `1` (`cheater`) is consistently specified (`pos_label=1`, `labels=[0, 1]`) across Stage 04 and Stage 05 (`04` Cell 28, `05` Cell 8).
4. **Independent arithmetic cross-verification:**
   - **Stage 04 (all 10 validation models):** Every confusion matrix sums to `4,667` (`2,231` pos + `2,436` neg). Recomputed Accuracy, Precision, Recall, F1, and Balanced Accuracy from `(TN, FP, FN, TP)` match `reports/metrics/stage04_validation_comparison.csv` and `stage04_experiment_metadata.json` within `<= 0.000049` (4-decimal rounding only).
   - **Stage 05 (test evaluation):** Recomputing all 14 scalar metrics (`total=4,754`, `accuracy=0.768406`, `precision=0.905301`, `recall=0.720683`, `f1=0.802511`, `balanced_accuracy=0.789432`, `specificity_tnr=0.858182`, `fpr=0.141818`, `fnr=0.279317`, `npv=0.620237`, `not_cheater f1=0.720061`, `error_rate=0.231594`, `macro_f1=0.761286`, `weighted_f1=0.773895`) from `TN=1,416, FP=234, FN=867, TP=2,237` yields **`0.000000` discrepancy** against `stage05_test_metrics.json`, `stage05_test_classification_report.csv`, and `stage05_test_confusion_matrix.csv`.
   - **Match-group error aggregation:** Summing all `48` rows of `reports/metrics/stage05/stage05_test_group_error_analysis.csv` reproduces `4,754` windows, `2,237` TP, `1,416` TN, `234` FP, `867` FN, and `1,101` total errors identically.

### 7.3 Scientific Limitations of the Evaluation
- **Prevalence shift across splits:** Test positive prevalence (`65.29%`) exceeds validation prevalence (`47.80%`), naturally inflating prevalence-sensitive metrics (`AP`: `0.9332` vs. `0.8985`, `Precision`: `0.9053` vs. `0.8873`, `F1`: `0.8025` vs. `0.7838`). On prevalence-invariant generalization metrics, test performance drops modestly relative to validation (`ROC-AUC`: `0.8643` vs. `0.8752` [`-0.0109`]; `Balanced Accuracy`: `0.7894` vs. `0.8101` [`-0.0207`]; `Specificity`: `0.8582` vs. `0.9183` [`-0.0601`]; `Recall`: `0.7207` vs. `0.7019` [`+0.0188`]). Stage 05 Cell 9 & 21 explain this transparently.
- **Clustered errors & lack of uncertainty intervals:** Test errors are concentrated across matches (`Top 10` of `48` test matches account for `51.59%` of all `1,101` errors; `cdata_file_249` alone accounts for `118` FNs / `10.72%` of all test errors). Neither Stage 04 nor Stage 05 reports match-group bootstrap confidence intervals.
- **Uncalibrated scores & single default threshold (`margin = 0.0`):** `SVC` outputs signed margin distances (`decision_function`), not calibrated probabilities.
- **Historical test-set access wording inconsistency:** `04A`–`04E`, `reports/stage04_audit_corrections.md`, and `05` accurately disclose that `04` Cell 9 read `X_test`/`y_test` for schema/finiteness verification and `04A`–`04E` incidentally read all rows before filtering to `val` (with zero fitting/tuning/scoring on test). However, archival `04_Model_Training_and_Tuning.ipynb` Cell 35 still outputs the legacy string *"Test split untouched"*.
- **Unexecuted `ncdata` diagnostic:** False-positive rate on the `61,110` legitimate-only `ncdata` windows has not been measured, leaving cross-collection domain shift unquantified.

---

## 8. Bonus Requirements Audit (+5 Points Total)

### 8.1 Bonus Requirement 1 — Newer Model Versions (+3 Points)
**Official Requirement (`Requirements.pdf`, p. 1–2):** *"Newer Model Versions: Try an upgraded version of a basic model we studied (for example, using newer tree variants instead of basic ID3 or CART)."*

- **Current Repository Audit Status:** **Not Completed** (zero upgraded/newer model variants exist in the workspace).
- **Planned Additional Bonus Model Status:** **Pending — Not Yet Provided or Audited.**
- **Direct verification:** Exhaustive keyword and artifact search across `notebooks/`, `src/`, `models/`, `reports/`, and `requirements.txt` confirmed **zero** implementations or saved models for any upgraded/newer model family (no `RandomForestClassifier`, `ExtraTreesClassifier`, `AdaBoostClassifier`, `GradientBoostingClassifier`, `HistGradientBoostingClassifier`, `XGBoost`, `LightGBM`, `CatBoost`, `MLPClassifier`, or sequence deep-learning models).
- **Why existing SVM kernels do not automatically claim this bonus:** The four SVM kernels (`LinearSVC`, `poly`, `rbf`, `sigmoid`) are standard classical kernel formulations taught within the core SVM curriculum (cited as Course Section 9 in `04D` and `stage04_independent_audit_report.md`), not upgraded/newer algorithmic successors comparable to modern tree ensembles (e.g., Random Forest, Gradient Boosting, HistGradientBoosting, XGBoost, LightGBM, CatBoost) over basic CART/ID3 decision trees.
- **Evidence required when the planned bonus model is provided:**
  1. Clear identification of the algorithm and explicit justification of why it is a genuine newer/upgraded version of a studied basic model.
  2. Strict adherence to existing leakage-free governance: trained exclusively on the exact Stage 02 `train` split (`20,176` windows, `221` groups) inside a `Pipeline` (with train-only `VarianceThreshold` and appropriate scaling if required), tuned via 5-fold `StratifiedGroupKFold` (`RANDOM_SEED = 42`, `scoring="average_precision"`) using `GridSearchCV`.
  3. Fair apples-to-apples validation comparison on the exact same `val` split (`4,667` windows, `48` groups) against the 10 classical models using identical metrics (`AP`, `ROC-AUC`, `Accuracy`, `Balanced Accuracy`, `Precision`, `Recall`, `F1`, Confusion Matrix, runtime, artifact size).
  4. Serialized `.joblib` artifact in `models/` and persisted validation metrics/metadata.
  5. Strict test-set governance: do **not** retroactively alter Stage 05's frozen RBF SVM test audit or use test scores to pick between the classical winner and the bonus model; if the bonus model is evaluated on the test set, clearly govern and disclose it as a separate pre-registered bonus comparison without invalidating the frozen Stage 05 primary report.

### 8.2 Bonus Requirement 2 — Simple App / GUI (+2 Points)
**Official Requirement (`Requirements.pdf`, p. 2):** *"Simple App / GUI: Make a simple screen where someone can type or pick new inputs and see what your final model predicts."*

- **Status:** **Not Completed.**
- **Direct verification:**
  - Inspected every directory and file in the repository (`src/`, `notebooks/`, `configs/`, `docs/`, `tests/`, root). Only `src/data/build_manifest.py` exists under `src/`; `src/features/`, `src/models/`, `src/evaluation/`, `configs/`, `docs/`, and `tests/` contain only empty `.gitkeep` files.
  - Zero occurrences of `streamlit`, `gradio`, `flask`, `fastapi`, `tkinter`, `PyQt`, or `dash` exist anywhere in the codebase or in `requirements.txt`.
- **Implementation readiness note (for future work, not executed here):** Because the frozen model `models/svm_rbf_pipeline.joblib` expects **`233` engineered window-level features** in exact column order (`feature_names_in_`) and embeds `VarianceThreshold(0.0)` + `StandardScaler()` internally, a practical GUI will need either (a) a Parquet file uploader/selector that runs Stage 03's deterministic 256-tick-to-233-feature extractor and passes the resulting DataFrame to `svm_rbf_pipeline.predict()` / `.decision_function()`, and/or (b) an interactive picker/form seeded from real sample windows where a user can inspect/edit key behavioral features before running inference.

---

## 9. GitHub Teamwork (3 Points)

- **Official Requirement (`Requirements.pdf`, p. 1–2):** *"GitHub Team Work: Put your code on GitHub, and make sure every team member contributes (commits, branches, or pull requests)."*
- **Status:** **User-confirmed — Pending any requested documentary verification.**
- **Audit Scope Note:** Per audit instructions, GitHub repository history, remote branches, pull requests, and contributor logs were not investigated, modified, or fabricated. *(Observational note from local workspace read-only `git status`: several local notebooks and reports currently appear untracked locally; the team should ensure all final deliverables are pushed cleanly to GitHub before final submission.)*

---

## 10. Individual Discussion (6 Points)

- **Official Requirement (`Requirements.pdf`, p. 2):** *"Individual discussion — 6 points."*
- **Status:** **Deferred — Outside the scope of this technical audit.**
- **Audit Scope Note:** Per audit instructions, individual discussion preparation is deferred and not marked completed.

---

## 11. Missing Requirements and Recommended Next Steps

The gaps below are prioritized by **academic grading impact**, **technical importance**, **risk to project validity**, and **execution dependencies**. *(Listed for planning only — none have been implemented.)*

| Priority | Gap / Task | Grading Impact | Technical Importance | Risk to Project Validity | Dependencies |
|---:|---|---|---|---|---|
| **P1** | **Verify complete course classification model list against lectures** (e.g., check whether KNN or another studied classifier was taught and omitted). | **High** (part of `6 pts` Model Training criterion) | High | High — omitting a studied classification algorithm directly risks losing core points. | Independent; requires checking external course syllabus / `Machine-Learning-Sections-2026.zip`. |
| **P2** | **Integrate, tune, and validate the planned Bonus Newer Model Version** (e.g., upgraded tree variant/ensemble) under identical Stage 02/04 grouped-CV & `GridSearchCV` rules. | **High (`+3` bonus pts)** | High | Medium — must preserve exact Stage 02 `train`/`val` splits and avoid contaminating frozen Stage 05 RBF SVM test results. | Should follow P1 so all modeling comparisons remain cleanly structured; independent of P3 unless bonus model becomes app option. |
| **P3** | **Build a Simple App / GUI** (e.g., Streamlit or Gradio) loading `models/svm_rbf_pipeline.joblib` (with Stage 03 window-feature extraction or sample picker + interactive inputs) to display predicted class & decision score. | **High (`+2` bonus pts)** | Medium | Low — strictly inference-only on frozen artifact; zero retraining risk. | Depends on frozen final model artifact (`models/svm_rbf_pipeline.joblib`, already ready) and reusing Stage 03 feature logic. |
| **P4** | **Update `README.md`, `requirements.txt`, and documentation consistency** (replace stale "not started" `README.md`, clarify missing `src/data/eda.py` reference in `01`, align `04` Cell 35 legacy "Test split untouched" wording if desired without rerunning, document Stage 04E → Stage 05 selection sign-off, ensure all final artifacts are committed/pushed to GitHub). | **Medium** (affects grader perception, GitHub presentation & discussion clarity) | Medium | Low — documentation-only; protects audit trail integrity. | Best finalized after P1–P3 so `README.md` and `requirements.txt` reflect the complete final submission. |
| **P5** | **Optional scientific strengthening (non-destructive add-ons):** (a) Execute the planned `ncdata` (`61,110` windows) source-shift false-positive diagnostic using the frozen RBF SVM; (b) compute match-group bootstrap confidence intervals on validation/test metrics; (c) add a clean default-vs-tuned CV gain summary table and/or isolated `class_weight`-only ablation on `train`→`val` (keeping Stage 05 test frozen). | **Low–Medium** (reinforces `6 pts` Preprocessing & `3 pts` Evaluation + `6 pts` Individual Discussion defense) | High | Low if kept strictly read-only on `models/svm_rbf_pipeline.joblib` (for `ncdata`/bootstrap) or strictly off the test set. | Independent of P3; coordinate with P2 if adding a bonus model. |
| **P6** | **Prepare for Individual Discussion** (align all 5 team members on pipeline design, leakage prevention, `cdata`/`ncdata`, `GridSearchCV`, class-weight trade-offs, and Stage 05 error analysis). | **Very High (`6 pts`)** | N/A (Oral defense) | None | Final step after P1–P5 are finalized. |

---

## 12. Final Readiness Verdict

### Categorized Compliance Summary
- **Requirements Satisfied (`Completed`):**
  - Dataset selection (`3 pts`) — real-world, large, messy CS2 dataset thoroughly audited and justified.
  - GridSearchCV / hyperparameter tuning (`3 pts`) — real `GridSearchCV` with 5-fold `StratifiedGroupKFold` executed across all 10 models (`145` candidates, `725` fits).
  - Evaluation using the right metrics (`3 pts`) — complete, leakage-controlled, mathematically verified CV, validation, and single-pass test evaluation.
  - Preprocessing sub-areas: Missing values (verified `0`), Duplicates (verified `0` + `127,553` augmented variants excluded), Outliers (IQR-audited, scientifically retained), Encoding (verified all-numeric / unnecessary), Scaling (leakage-free train-only pipelines verified on all 10 `.joblib` artifacts), Dataset-specific preparation (`233` window features, `VarianceThreshold`, match-grouped split).
- **Requirements Partially Satisfied (`Partially Completed`):**
  - Data cleaning & preprocessing (`6 pts`) — strong overall, with minor caveats on Class Imbalance (mitigated via tuned `class_weight="balanced"` for 6/7 supporting models, but no resampling test, Naive Bayes variants unbalanced, and class-weight comparison confounded with other tuned parameters in 2 models).
- **Items Awaiting Additional Evidence (`Not Independently Verified` / `User-Confirmed` / `Deferred`):**
  - Model training coverage of *all studied course models* (`6 pts` criterion) — **Not independently verified** (10 models across 4 families are complete and best-model selection is well-justified, but the external course syllabus is not in this workspace).
  - GitHub teamwork (`3 pts`) — **User-confirmed — Pending any requested documentary verification.**
  - Individual discussion (`6 pts`) — **Deferred — Outside the scope of this technical audit.**
- **Bonus Opportunities (`+5 pts` currently unclaimed):**
  - Newer Model Versions (`+3 pts`) — **Pending — Not Yet Provided or Audited** (currently **Not Completed**).
  - Simple App / GUI (`+2 pts`) — **Not Completed.**

### Provisional Score Assessment (Evidence-Supported Only)

| Criterion | Max Points | Provisional Technical Assessment | Basis / Condition |
|---|---:|---|---|
| Dataset selection | 3 | **3 / 3** | Directly verified in full. |
| Data cleaning & pre-processing | 6 | **5–6 / 6** | Directly verified; 1-point range reflects strictness on class-imbalance ablation/resampling. |
| Training all studied models & best-model choice | 6 | **Unverified ceiling (5–6 / 6 *if syllabus-complete*)** | 10 models & rationale verified; full syllabus coverage **Not independently verified**. |
| GridSearchCV / hyperparameter tuning | 3 | **3 / 3** | Genuine `GridSearchCV` execution directly verified across all 10 models. |
| Evaluation using the right metrics | 3 | **3 / 3** | All required + extended metrics and Stage 05 protocol verified with `0.000000` math error. |
| GitHub teamwork | 3 | **Not scored here** | `User-confirmed — Pending any requested documentary verification.` |
| Individual discussion | 6 | **Not scored here** | `Deferred — Outside the scope of this technical audit.` |
| **Technically Audited Core Subtotal** | **21** *(of 30)* | **19–21 / 21** *(conditional on syllabus check)* | Excluding 3 pts GitHub (user-confirmed) and 6 pts Discussion (deferred). |
| Bonus B1: Newer model versions | +3 | **0 / +3** *(Pending)* | Planned model not yet provided or audited. |
| Bonus B2: Simple App / GUI | +2 | **0 / +2** *(Not Completed)* | No GUI/app exists yet. |

### Recommended Order of Work
1. **Confirm course syllabus model coverage** (check whether KNN or any other studied classification algorithm must be added).
2. **Implement and audit the planned Newer Model Version bonus (`+3 pts`)** under identical Stage 02/04 grouped-CV `GridSearchCV` rules without compromising Stage 05 test isolation.
3. **Build the Simple App / GUI (`+2 pts`)** wrapping the frozen `models/svm_rbf_pipeline.joblib` (and Stage 03 feature extractor / sample selector).
4. **Polish project documentation & optional diagnostics** (`README.md`, `requirements.txt`, `ncdata` source-shift diagnostic, match-group CIs) and ensure everything is committed and pushed to GitHub.
5. **Prepare all team members for the Individual Discussion (`6 pts`).**
