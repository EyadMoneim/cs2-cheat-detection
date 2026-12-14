# CS2 Intelligence Lab — REST API Contract

Base URL is configured on the frontend via `VITE_API_BASE_URL` (default local: `http://127.0.0.1:8000`).

All error responses follow a uniform Pydantic envelope:

```json
{
  "error": {
    "code": "STRING_ERROR_CODE",
    "message": "Human-readable explanation without internal paths or stack traces.",
    "details": {}
  }
}
```

---

## 1. `GET /api/health`

Verifies backend availability, Stage 03 pipeline readiness, upload limits, loaded model provenance, and runtime library versions.

**Response `200 OK`:**
```json
{
  "status": "ok",
  "service": "CS2 Intelligence Lab API",
  "version": "1.0.0",
  "official_model_id": "svm_rbf",
  "stage03_pipeline_ready": true,
  "raw_input_shape": [256, 44],
  "engineered_feature_count": 233,
  "max_upload_bytes": 5242880,
  "loaded_models": [
    {
      "model_id": "svm_rbf",
      "display_name": "RBF SVM (Official Final Model)",
      "role": "official",
      "loaded": true,
      "input_features": 233,
      "active_features": 229,
      "artifact_sha256_prefix": "760a69e74eb7"
    },
    {
      "model_id": "random_forest_bonus",
      "display_name": "Random Forest (Bonus Ensemble)",
      "role": "bonus",
      "loaded": true,
      "input_features": 233,
      "active_features": 229,
      "artifact_sha256_prefix": "c94dd80232d9"
    }
  ],
  "runtime": {
    "python": "3.12.4",
    "platform": "Windows",
    "scikit_learn": "1.10.0",
    "numpy": "2.5.5",
    "pandas": "3.1.2",
    "pyarrow": "26.0.1"
  }
}
```

---

## 2. `GET /api/models`

Lists all loaded inference pipelines with exact score semantics, governance rules, preprocessing steps, hyperparameters, dropped zero-variance features, and SHA-256 artifact prefix.

- `svm_rbf`: `role="official"`, `has_frozen_test_evaluation=true`, `score_type="decision_function"`, `decision_threshold=0.0`, `is_calibrated_probability=false`.
- `random_forest_bonus`: `role="bonus"`, `has_frozen_test_evaluation=false`, `score_type="predict_proba"`, `decision_threshold=0.5`, `is_calibrated_probability=false`.

---

## 3. `GET /api/dashboard/overview`

Returns verified project summary data loaded from `reports/metrics/`:

- Primary `cdata` cohort counts (`29,597` windows, `317` match groups, `0` overlap, `61,110` excluded `ncdata` windows).
- Train (`20,176` / `221`), Validation (`4,667` / `48`), and Frozen Test (`4,754` / `48`) split breakdowns.
- Stage 03 feature pipeline breakdown (`256×44 → 233 → 229`).
- Official RBF SVM frozen Stage 05 Test summary and Stage 04 Validation summary.
- Bonus Random Forest Stage 04F Validation-only summary.
- Ranked 11-model validation highlights (`model_highlights`).
- Mandatory academic limitations list.

---

## 4. `GET /api/evaluation/models`

Returns the complete 11-model validation comparison table (10 Stage 04 classical models + 1 Stage 04F Bonus Random Forest), Stage 05 frozen test metrics for `svm_rbf`, class-imbalance comparison rows, and governance notes.

---

## 5. `GET /api/evaluation/{model_id}`

Returns detailed evaluation data for any of the 11 models (`svm_rbf`, `random_forest_bonus`, `logistic_regression`, `svm_linear`, `svm_sigmoid`, `svm_poly`, `decision_tree_gini`, `decision_tree_entropy`, `multinomial_nb`, `bernoulli_nb`, `gaussian_nb`).

- `validation_metrics` and `validation_confusion_matrix`: always populated from Stage 04 / 04F reports.
- `test_evaluation`: populated **only** for `svm_rbf` (Stage 05 frozen test metrics, confusion matrix, classwise report, decision score distribution summary, and 48-match group error analysis). Strictly `null` for `random_forest_bonus` and all other Stage 04 models.
- `feature_importance`: top-25 descriptive Gini impurity importance table populated **only** for `random_forest_bonus` (from `reports/metrics/stage04/random_forest_feature_importance.csv`); `null` otherwise.
- `figures`: list of approved whitelisted figure references pointing to `/api/evaluation/figures/{figure_id}`.

**Error `404 Not Found`:** `MODEL_EVALUATION_NOT_FOUND` for unknown model IDs.

---

## 6. `GET /api/evaluation/figures/{figure_id}`

Serves strictly whitelisted approved PNG evaluation curves from `reports/figures/` with `Cache-Control: public, max-age=3600`. Unknown IDs or path-traversal attempts return `404` (`FIGURE_NOT_FOUND`).

---

## 7. `POST /api/validate-window`

**Request:** `multipart/form-data`
- `file` (required): Single `.parquet` context window file.

**Response `200 OK`:**
```json
{
  "valid": true,
  "filename": "cdata-cheater-file_0-Player_3-kill_0.parquet",
  "file_size_bytes": 41212,
  "checks_passed": [
    "Valid Apache Parquet binary structure",
    "Exact shape: 256 ticks x 44 raw features",
    "Exact Stage 03 column names and ordering",
    "All 44 raw columns verified float32",
    "Zero null, NaN, +inf, or -inf values",
    "Binary indicators in {0.0, 1.0} and map indicators constant across all 256 ticks",
    "Stage 03 aggregation produced 233 finite float32 engineered features"
  ],
  "window_summary": {
    "ticks": 256,
    "raw_features": 44,
    "engineered_features": 233,
    "detected_map": "dust2",
    "primary_weapon": "auto_rifle",
    "shots_fired": 12,
    "kills_in_window": 1,
    "headshot_kill": true,
    "wallbang_kill": false,
    "smoke_kill": false,
    "mean_attacker_vel": 0.3214,
    "max_yaw_delta": 0.1942
  },
  "message": "Context window passed all Stage 03 schema, type, finiteness, and structural checks."
}
```

---

## 8. `POST /api/predict`

**Request:** `multipart/form-data`
- `file` (required): Single `.parquet` context window file.
- `model_id` (optional, default `"svm_rbf"`): `"svm_rbf"` or `"random_forest_bonus"`.

**Response `200 OK`:**
```json
{
  "filename": "sample_window.parquet",
  "file_size_bytes": 41212,
  "prediction": 1,
  "predicted_label": "cheater",
  "window_assessment": "The supplied 256-tick context window exhibits feature patterns associated with the positive class ('cheater')...",
  "score": {
    "value": 1.48231,
    "score_type": "decision_function",
    "decision_threshold": 0.0,
    "unit_label": "Signed margin (decision_function)",
    "is_calibrated_probability": false,
    "interpretation": "Signed margin of +1.4823 lies above the 0.00 decision hyperplane..."
  },
  "model_provenance": {
    "model_id": "svm_rbf",
    "display_name": "RBF SVM (Official Final Model)",
    "role": "official",
    "role_label": "Official Final Model (Stage 05 Test-Evaluated)",
    "evaluation_governance": "...",
    "pipeline_steps": ["vt", "scaler", "clf"],
    "preprocessing": "VarianceThreshold(0.0) + StandardScaler",
    "input_features": 233,
    "active_features": 229,
    "artifact_sha256_prefix": "760a69e74eb7"
  },
  "window_summary": { "...": "..." },
  "inference_time_ms": 18.4,
  "limitations": ["..."]
}
```

### Structured Error Codes (`POST /api/validate-window` & `POST /api/predict`)

| HTTP Status | Error Code | Condition |
| --- | --- | --- |
| `413` | `FILE_TOO_LARGE` | File exceeds `CS2_LAB_MAX_UPLOAD_BYTES` |
| `415` | `UNSUPPORTED_FILE_FORMAT` | Filename does not end with `.parquet` |
| `422` | `EMPTY_FILE` | 0-byte upload |
| `422` | `INVALID_PARQUET` | Corrupt or unreadable Parquet bytes |
| `422` | `INVALID_ROW_COUNT` | Row count != 256 or column count != 44 |
| `422` | `COLUMN_SCHEMA_MISMATCH` | Missing or unexpected raw column names |
| `422` | `COLUMN_ORDER_MISMATCH` | Exact 44 names present but out of Stage 03 order |
| `422` | `INVALID_COLUMN_DTYPE` | Any raw column is not `float32` |
| `422` | `NON_FINITE_VALUES` | Contains null, `NaN`, `+inf`, or `-inf` |
| `422` | `INVALID_BINARY_VALUES` | Binary/map column contains value outside `{0.0, 1.0}` |
| `422` | `NON_CONSTANT_MAP_INDICATOR` | Map indicator varies across the 256 ticks |
| `404` | `UNKNOWN_MODEL_ID` | Requested `model_id` is not registered |
| `503` | `MODEL_NOT_READY` | Startup model registry unavailable |
| `500` | `INFERENCE_INTERNAL_ERROR` | Sanitized unexpected server error |
