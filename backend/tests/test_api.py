"""End-to-end FastAPI test suite for CS2 Intelligence Lab."""

from __future__ import annotations

import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import Settings, get_settings
from backend.app.main import create_app
from src.features.stage03_window_features import (
    ENGINEERED_FEATURE_COLUMNS,
    EXPECTED_TICKS,
    RAW_FEATURE_COLUMNS,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_PARQUET = PROJECT_ROOT / "data" / "processed" / "cdata_window_features.parquet"


@pytest.fixture(scope="module")
def client() -> TestClient:
    base = get_settings()
    test_settings = Settings(
        app_name=base.app_name,
        app_version=base.app_version,
        project_root=base.project_root,
        models_dir=base.models_dir,
        metrics_dir=base.metrics_dir,
        figures_dir=base.figures_dir,
        cors_origins=("http://localhost:5173", "https://cs2-lab.vercel.app"),
        cors_origin_regex=None,
        max_upload_bytes=1_048_576,
        host=base.host,
        port=base.port,
    )
    app = create_app(test_settings)
    with TestClient(app) as tc:
        yield tc


def _build_synthetic_parquet_bytes() -> bytes:
    rng = np.random.default_rng(7)
    data: dict[str, np.ndarray] = {}
    for col in RAW_FEATURE_COLUMNS:
        if col.startswith("map_"):
            data[col] = np.full(EXPECTED_TICKS, 1.0 if col == "map_mirage" else 0.0, dtype=np.float32)
        elif col in {
            "attacker_shot",
            "attacker_kill",
            "is_kill_headshot",
            "is_kill_through_smoke",
            "is_kill_wallbang",
            "attacker_midair",
            "attacker_weapon_knife",
            "attacker_weapon_auto_rifle",
            "attacker_weapon_semi_rifle",
            "attacker_weapon_pistol",
            "attacker_weapon_grenade",
            "attacker_weapon_smg",
            "attacker_weapon_shotgun",
        }:
            vals = np.zeros(EXPECTED_TICKS, dtype=np.float32)
            if col == "attacker_weapon_semi_rifle":
                vals[:] = 1.0
            elif col in {"attacker_shot", "attacker_kill", "is_kill_headshot"}:
                vals[250] = 1.0
            data[col] = vals
        elif col == "victim_noise":
            data[col] = np.zeros(EXPECTED_TICKS, dtype=np.float32)
        else:
            data[col] = rng.uniform(0.0, 1.0, size=EXPECTED_TICKS).astype(np.float32)
    df = pd.DataFrame(data)
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), buf)
    return buf.getvalue()


def _find_real_val_window() -> tuple[Path, pd.Series] | None:
    if not PROCESSED_PARQUET.is_file():
        return None
    df = pd.read_parquet(PROCESSED_PARQUET)
    val_rows = df[df["split"] == "val"].head(5)
    for _, row in val_rows.iterrows():
        candidate = Path(str(row["filepath"]))
        if candidate.is_file():
            return candidate, row
    return None


def test_health_and_no_local_path_leakage(client: TestClient) -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["official_model_id"] == "svm_rbf"
    assert body["raw_input_shape"] == [256, 44]
    assert body["engineered_feature_count"] == 233
    assert len(body["loaded_models"]) == 2
    raw_text = json.dumps(body)
    assert "D:\\" not in raw_text and "C:\\" not in raw_text and ".joblib" not in raw_text


def test_models_and_dashboard_overview(client: TestClient) -> None:
    models_resp = client.get("/api/models")
    assert models_resp.status_code == 200
    models_body = models_resp.json()
    assert models_body["official_model_id"] == "svm_rbf"
    by_id = {m["model_id"]: m for m in models_body["models"]}
    assert by_id["svm_rbf"]["score_semantics"]["score_type"] == "decision_function"
    assert by_id["svm_rbf"]["score_semantics"]["is_calibrated_probability"] is False
    assert by_id["svm_rbf"]["has_frozen_test_evaluation"] is True
    assert by_id["random_forest_bonus"]["has_frozen_test_evaluation"] is False

    dash_resp = client.get("/api/dashboard/overview")
    assert dash_resp.status_code == 200
    dash = dash_resp.json()
    assert dash["dataset"]["total_windows"] == 29597
    assert dash["official_test_summary"]["metrics"]["average_precision"] == pytest.approx(0.933207, abs=1e-6)
    assert len(dash["model_highlights"]) == 11


def test_evaluation_governance_separation(client: TestClient) -> None:
    eval_list = client.get("/api/evaluation/models")
    assert eval_list.status_code == 200
    assert len(eval_list.json()["models"]) == 11

    svm_detail = client.get("/api/evaluation/svm_rbf")
    assert svm_detail.status_code == 200
    svm_body = svm_detail.json()
    assert svm_body["test_evaluation"] is not None
    assert svm_body["test_evaluation"]["confusion_matrix"]["tn"] == 1416
    assert svm_body["test_evaluation"]["confusion_matrix"]["tp"] == 2237
    assert len(svm_body["test_evaluation"]["group_errors"]) == 48
    assert svm_body["feature_importance"] is None

    rf_detail = client.get("/api/evaluation/random_forest_bonus")
    assert rf_detail.status_code == 200
    rf_body = rf_detail.json()
    # Bonus Random Forest MUST NOT have test evaluation
    assert rf_body["test_evaluation"] is None
    assert rf_body["feature_importance"] is not None
    assert len(rf_body["feature_importance"]) == 25
    assert rf_body["feature_importance"][0]["feature"] == "attacker_shot__active_count"

    fig_resp = client.get("/api/evaluation/figures/stage05_svm_rbf_roc")
    assert fig_resp.status_code == 200
    assert fig_resp.headers["content-type"] == "image/png"

    bad_fig = client.get("/api/evaluation/figures/..%2F..%2FREADME.md")
    assert bad_fig.status_code == 404


def test_validate_and_predict_consistency_against_saved_pipelines(client: TestClient) -> None:
    sample = _find_real_val_window()
    if sample is not None:
        raw_path, processed_row = sample
        payload = raw_path.read_bytes()
        filename = raw_path.name
    else:
        payload = _build_synthetic_parquet_bytes()
        filename = "synthetic_window.parquet"
        processed_row = None

    val_resp = client.post(
        "/api/validate-window",
        files={"file": (filename, payload, "application/octet-stream")},
    )
    assert val_resp.status_code == 200
    assert val_resp.json()["valid"] is True

    # 1. Official RBF SVM prediction
    svm_resp = client.post(
        "/api/predict",
        files={"file": (filename, payload, "application/octet-stream")},
        data={"model_id": "svm_rbf"},
    )
    assert svm_resp.status_code == 200
    svm_body = svm_resp.json()
    assert svm_body["score"]["score_type"] == "decision_function"
    assert svm_body["score"]["is_calibrated_probability"] is False
    assert svm_body["model_provenance"]["model_id"] == "svm_rbf"

    # 2. Bonus Random Forest prediction
    rf_resp = client.post(
        "/api/predict",
        files={"file": (filename, payload, "application/octet-stream")},
        data={"model_id": "random_forest_bonus"},
    )
    assert rf_resp.status_code == 200
    rf_body = rf_resp.json()
    assert rf_body["score"]["score_type"] == "predict_proba"
    assert rf_body["score"]["is_calibrated_probability"] is False

    # 3. Direct consistency check against saved .joblib pipelines using Stage 03 features
    if processed_row is not None:
        ref_x = pd.DataFrame(
            [processed_row[list(ENGINEERED_FEATURE_COLUMNS)].to_numpy(dtype=np.float32)],
            columns=list(ENGINEERED_FEATURE_COLUMNS),
        )
        svm_pipe = joblib.load(PROJECT_ROOT / "models" / "svm_rbf_pipeline.joblib")
        rf_pipe = joblib.load(PROJECT_ROOT / "models" / "random_forest_pipeline.joblib")

        assert svm_body["prediction"] == int(svm_pipe.predict(ref_x)[0])
        assert svm_body["score"]["value"] == pytest.approx(float(svm_pipe.decision_function(ref_x)[0]), abs=1e-5)
        assert rf_body["prediction"] == int(rf_pipe.predict(ref_x)[0])
        assert rf_body["score"]["value"] == pytest.approx(float(rf_pipe.predict_proba(ref_x)[0, 1]), abs=1e-5)


def test_invalid_upload_rejections(client: TestClient) -> None:
    # Unsupported format
    r1 = client.post("/api/predict", files={"file": ("bad.csv", b"a,b\n1,2", "text/csv")})
    assert r1.status_code == 415
    assert r1.json()["error"]["code"] == "UNSUPPORTED_FILE_FORMAT"

    # Corrupt parquet bytes
    r2 = client.post("/api/predict", files={"file": ("corrupt.parquet", b"NOT_PARQUET_BYTES", "application/octet-stream")})
    assert r2.status_code == 422
    assert r2.json()["error"]["code"] == "INVALID_PARQUET"

    # Empty parquet
    r3 = client.post("/api/validate-window", files={"file": ("empty.parquet", b"", "application/octet-stream")})
    assert r3.status_code == 422
    assert r3.json()["error"]["code"] == "EMPTY_FILE"

    # Oversized upload (> 1 MB test limit)
    r4 = client.post("/api/validate-window", files={"file": ("huge.parquet", b"0" * 1_100_000, "application/octet-stream")})
    assert r4.status_code == 413
    assert r4.json()["error"]["code"] == "FILE_TOO_LARGE"

    # Unknown model id
    valid_bytes = _build_synthetic_parquet_bytes()
    r5 = client.post(
        "/api/predict",
        files={"file": ("ok.parquet", valid_bytes, "application/octet-stream")},
        data={"model_id": "nonexistent_model"},
    )
    assert r5.status_code == 404
    assert r5.json()["error"]["code"] == "UNKNOWN_MODEL_ID"


def test_cors_allows_configured_and_blocks_unknown_origins(client: TestClient) -> None:
    allowed = client.options(
        "/api/health",
        headers={
            "Origin": "https://cs2-lab.vercel.app",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert allowed.status_code == 200
    assert allowed.headers.get("access-control-allow-origin") == "https://cs2-lab.vercel.app"

    disallowed = client.options(
        "/api/health",
        headers={
            "Origin": "https://untrusted.example",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert disallowed.headers.get("access-control-allow-origin") is None
