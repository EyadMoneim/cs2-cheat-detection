# CS2 Intelligence Lab — Web Application Architecture

**CS2 Intelligence Lab** is an academic demonstration web application built around the approved machine learning pipelines of the **CS2 Cheat Detection** university project.

> **Important Scope Notice:** This application is an academic demonstration tool, not a production anti-cheat enforcement system. Because the CS2CD dataset uses weak player-level labels, every prediction applies strictly to the supplied 256-tick gameplay context window and must never be presented as proof that a player cheated. The classifier is strictly binary (`cheater` vs. `not_cheater`) and does not identify aimbot, wallhack, or any cheat subtype.

---

## 1. Repository Integration Overview

All existing ML notebooks, datasets, model artifacts (`models/*.joblib`), and evaluation outputs (`reports/metrics/`, `reports/figures/`) remain untouched and reproducible.

```text
Project/
├── src/features/
│   └── stage03_window_features.py     # Exact Stage 03 256x44 -> 233 feature extractor (from Notebook 03)
├── backend/
│   ├── requirements.txt               # FastAPI, Uvicorn, python-multipart, pytest
│   ├── .env.example                   # CORS, upload limit, bind host/port configuration
│   ├── app/
│   │   ├── main.py                    # FastAPI app factory, lifespan startup loader, CORS
│   │   ├── core/
│   │   │   ├── config.py              # Environment-driven Settings
│   │   │   └── constants.py           # Official/bonus IDs, disclaimers, whitelisted figure IDs
│   │   ├── schemas/api.py             # Pydantic response & error contracts
│   │   ├── services/
│   │   │   ├── model_registry.py      # Startup-only joblib loader with SHA-256 & feature_names_in_ checks
│   │   │   ├── evaluation_store.py    # Read-only loader for frozen Stage 04 / 04F / 05 reports
│   │   │   └── inference.py           # Bounded upload checks + Stage 03 transform + pipeline inference
│   │   └── api/routes.py              # REST endpoints under /api
│   └── tests/
│       ├── test_feature_engineering.py # Bit-for-bit Stage 03 parity & invalid input tests
│       └── test_api.py                # FastAPI endpoint, governance, consistency & CORS tests
├── frontend/
│   ├── vercel.json                    # SPA rewrite rule for Vercel deployment
│   ├── .env.example                   # VITE_API_BASE_URL configuration
│   └── src/
│       ├── app/App.tsx                # Router, MotionConfig reducedMotion="user", AppShell
│       ├── api/client.ts              # Fetch client + structured ApiClientError handling
│       ├── schemas/api.ts             # Shared TypeScript API contracts
│       ├── hooks/                     # useTheme, useBackendHealth, useAnimatedNumber
│       ├── lib/                       # format.ts, historyStorage.ts (summary-only localStorage)
│       ├── components/                # AppShell, EChart wrapper, StatusNotices
│       ├── styles/                    # tokens.css (dark/light tokens), global.css
│       └── features/
│           ├── dashboard/             # Overview Dashboard (real dataset, split & benchmark charts)
│           ├── analyze-window/        # Parquet drag-and-drop upload, schema check & inference UI
│           ├── evaluation/            # 11-model validation table, Stage 05 test diagnostics, curves
│           └── history/               # Browser-only summary history with privacy notice
└── docs/
    ├── WEB_APPLICATION.md             # This document
    ├── API_CONTRACT.md                # REST endpoints & schemas
    └── DEPLOYMENT_GUIDE.md            # Local run, Cloudflare Tunnel & Vercel deployment
```

---

## 2. Machine Learning Integrity & Governance

1. **Exact Stage 03 Feature Engineering Reuse (`src/features/stage03_window_features.py`):**
   - Extracted verbatim from `notebooks/03_Feature_Engineering.ipynb` (Cells 7, 11, and 13).
   - Enforces exact shape `(256, 44)`, exact 44-column name/order match, `float32` Arrow column types, zero nulls/NaN/±inf values, binary values in `{0.0, 1.0}`, and window-constant map indicators across all 256 ticks.
   - Computes intermediate statistics in `float64` (including exact centered OLS slope weights across ticks `0..255`) and casts to `float32`, yielding the exact 233-column `ENGINEERED_FEATURE_COLUMNS` order.
   - Verified **bit-for-bit identical (`0.0` float32 diff)** against `data/processed/cdata_window_features.parquet`.
   - The browser **never** computes, imputes, normalizes, or reorders ML features; it performs only lightweight `.parquet` extension, size, and `PAR1` header/footer checks before uploading the raw window to FastAPI.

2. **Frozen Trained Pipeline Loading (`backend/app/services/model_registry.py`):**
   - Loads `models/svm_rbf_pipeline.joblib` (Official Final Model) and `models/random_forest_pipeline.joblib` (Bonus Ensemble) **once at server startup** via FastAPI lifespan.
   - Verifies SHA-256 digests against the frozen Stage 05 / Stage 04F metadata JSON files and verifies `pipeline.n_features_in_ == 233` and exact `pipeline.feature_names_in_` match.
   - Never fits scalers, variance thresholds, imputers, or classifiers on inference inputs.
   - Filenames, match IDs, and player IDs are never used as prediction features.

3. **Score Semantics & Calibration Restraint:**
   - **Official RBF SVM (`svm_rbf`):** Outputs `decision_function` (unbounded signed distance to the hyperplane, decision boundary `0.0`). Explicitly labeled as **not a calibrated probability**.
   - **Bonus Random Forest (`random_forest_bonus`):** Outputs `predict_proba[:, 1]` (300-tree ensemble vote fraction, threshold `0.50`). Explicitly labeled as **uncalibrated** (no Platt scaling or isotonic calibration was fitted).

4. **Validation vs. Frozen Test Split Separation:**
   - **Official RBF SVM:** Displays both Stage 04 Validation metrics (4,667 windows) and its frozen Stage 05 Test evaluation (4,754 windows across 48 unseen match groups).
   - **Bonus Random Forest & 9 Stage 04 Baselines:** Display Stage 04 / 04F Validation metrics **only**. Test-set evaluation is deliberately locked (`test_evaluation: null`) to preserve single-model test-set integrity.

---

## 3. Local Development Commands

### Backend (from repository root)
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

### Frontend (from `frontend/`)
```powershell
Set-Location frontend
Copy-Item .env.example .env.local
npm install
npm run dev
```

Open `http://localhost:5173`.

### Running Automated Verification
```powershell
# Backend unit, Stage 03 parity, inference consistency & API tests
.\.venv\Scripts\python.exe -m pytest -v backend/tests

# Frontend TypeScript check & production build
Set-Location frontend
npm run typecheck
npm run build
```

---

## 4. Security & Known Limitations

- **CORS is not authentication:** Restricting `CS2_LAB_CORS_ORIGINS` prevents arbitrary websites from reading API responses in browsers, but any direct HTTP client (such as `curl`) that discovers the public Cloudflare Tunnel URL can call the demo API. For an academic demonstration, keep the tunnel running only during presentations/testing or add Cloudflare Access if persistent public exposure is required.
- **No rate limiting:** FastAPI does not include distributed rate limiting; Cloudflare Tunnel / WAF rules should be used if exposed beyond TA demonstrations.
- **Upload bounds:** Uploads are streamed with an early abort at `CS2_LAB_MAX_UPLOAD_BYTES` (default 5 MB; valid CS2CD windows are ~40 KB).
- **No server-side file retention:** Uploaded Parquet bytes are processed in memory and discarded immediately after inference. Analysis history stores only minimal prediction summaries in browser `localStorage`.
- **No filesystem exposure:** Static evaluation figures are served only via a static whitelist (`WHITELISTED_FIGURES`) and API responses never include local disk paths or Python stack traces.
