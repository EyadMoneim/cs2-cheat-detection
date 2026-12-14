"""Approved Stage 03 feature engineering pipeline for CS2 Cheat Detection.

Extracted verbatim from ``notebooks/03_Feature_Engineering.ipynb`` so that
online FastAPI inference reproduces the exact 256x44 -> 233 float32
representation consumed by all trained Stage 04 / 04F / 05 scikit-learn
pipelines without approximation, refitting, or column drift.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

EXPECTED_TICKS: int = 256
EXPECTED_RAW_FEATURES: int = 44

# Exact 44-column raw schema from verified CS2CD Parquet context windows
RAW_FEATURE_COLUMNS: tuple[str, ...] = (
    "attacker_X",
    "attacker_Y",
    "attacker_Z",
    "attacker_vel",
    "attacker_pitch",
    "attacker_yaw",
    "attacker_pitch_delta",
    "attacker_yaw_delta",
    "attacker_pitch_head_delta",
    "attacker_yaw_head_delta",
    "attacker_flashed",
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
    "victim_X",
    "victim_Y",
    "victim_Z",
    "victim_health",
    "victim_noise",
    "map_dust2",
    "map_mirage",
    "map_inferno",
    "map_train",
    "map_nuke",
    "map_ancient",
    "map_vertigo",
    "map_anubis",
    "map_office",
    "map_overpass",
    "map_basalt",
    "map_edin",
    "map_italy",
    "map_thera",
    "map_mills",
)

# Mutually exclusive raw feature groups (Stage 03 Cell 11)
CONTINUOUS_FEATURES: tuple[str, ...] = (
    "attacker_X",
    "attacker_Y",
    "attacker_Z",
    "attacker_vel",
    "attacker_pitch",
    "attacker_yaw",
    "attacker_pitch_delta",
    "attacker_yaw_delta",
    "attacker_pitch_head_delta",
    "attacker_yaw_head_delta",
    "attacker_flashed",
    "victim_X",
    "victim_Y",
    "victim_Z",
    "victim_health",
    "victim_noise",
)

BINARY_EVENT_FEATURES: tuple[str, ...] = (
    "attacker_shot",
    "attacker_kill",
    "is_kill_headshot",
    "is_kill_through_smoke",
    "is_kill_wallbang",
)

BINARY_STATE_FEATURES: tuple[str, ...] = (
    "attacker_midair",
    "attacker_weapon_knife",
    "attacker_weapon_auto_rifle",
    "attacker_weapon_semi_rifle",
    "attacker_weapon_pistol",
    "attacker_weapon_grenade",
    "attacker_weapon_smg",
    "attacker_weapon_shotgun",
)

MAP_INDICATOR_FEATURES: tuple[str, ...] = (
    "map_dust2",
    "map_mirage",
    "map_inferno",
    "map_train",
    "map_nuke",
    "map_ancient",
    "map_vertigo",
    "map_anubis",
    "map_office",
    "map_overpass",
    "map_basalt",
    "map_edin",
    "map_italy",
    "map_thera",
    "map_mills",
)

CONTINUOUS_STATS: tuple[str, ...] = (
    "mean",
    "std",
    "min",
    "max",
    "p25",
    "median",
    "p75",
    "range",
    "first",
    "last",
    "net_change",
    "slope",
)
BINARY_EVENT_STATS: tuple[str, ...] = ("active_count", "any_active")
BINARY_STATE_STATS: tuple[str, ...] = ("active_ratio", "any_active")
MAP_INDICATOR_STATS: tuple[str, ...] = ("is_active",)

# Deterministic 233-column engineered feature order matching cdata_window_features.parquet
ENGINEERED_FEATURE_COLUMNS: tuple[str, ...] = tuple(
    [f"{col}__{stat}" for col in CONTINUOUS_FEATURES for stat in CONTINUOUS_STATS]
    + [f"{col}__{stat}" for col in BINARY_EVENT_FEATURES for stat in BINARY_EVENT_STATS]
    + [f"{col}__{stat}" for col in BINARY_STATE_FEATURES for stat in BINARY_STATE_STATS]
    + [f"{col}__{stat}" for col in MAP_INDICATOR_FEATURES for stat in MAP_INDICATOR_STATS]
)

EXPECTED_ENGINEERED_FEATURES: int = len(ENGINEERED_FEATURE_COLUMNS)

# Structural assertions at import time
_ALL_GROUPED = (
    CONTINUOUS_FEATURES
    + BINARY_EVENT_FEATURES
    + BINARY_STATE_FEATURES
    + MAP_INDICATOR_FEATURES
)
assert len(RAW_FEATURE_COLUMNS) == EXPECTED_RAW_FEATURES
assert len(_ALL_GROUPED) == EXPECTED_RAW_FEATURES
assert len(set(_ALL_GROUPED)) == EXPECTED_RAW_FEATURES
assert set(_ALL_GROUPED) == set(RAW_FEATURE_COLUMNS)
assert EXPECTED_ENGINEERED_FEATURES == 233

# Precomputed index mappings and exact OLS slope weights (Stage 03 Cell 11)
_COL_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(RAW_FEATURE_COLUMNS)}
_CONT_IDX = np.array([_COL_TO_IDX[c] for c in CONTINUOUS_FEATURES], dtype=np.intp)
_BIN_EVENT_IDX = np.array([_COL_TO_IDX[c] for c in BINARY_EVENT_FEATURES], dtype=np.intp)
_BIN_STATE_IDX = np.array([_COL_TO_IDX[c] for c in BINARY_STATE_FEATURES], dtype=np.intp)
_MAP_IDX = np.array([_COL_TO_IDX[c] for c in MAP_INDICATOR_FEATURES], dtype=np.intp)
_ALL_BINARY_IDX = np.concatenate([_BIN_EVENT_IDX, _BIN_STATE_IDX, _MAP_IDX])

_TICKS = np.arange(EXPECTED_TICKS, dtype=np.float64)
_T_CENTERED = _TICKS - _TICKS.mean()
_T_SLOPE_WEIGHTS = _T_CENTERED / np.sum(_T_CENTERED**2)


class WindowValidationError(ValueError):
    """Structured error raised when an uploaded context window fails Stage 03 checks."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}


@dataclass(frozen=True)
class ValidatedWindow:
    """Validated raw 256x44 window and its exact Stage 03 233-feature vector."""

    feature_vector: np.ndarray
    feature_frame: pd.DataFrame
    telemetry_summary: dict[str, Any]


def extract_window_features(raw_arr: np.ndarray) -> np.ndarray:
    """Transform one validated (256, 44) float32 window into a (233,) float32 vector.

    Matches ``notebooks/03_Feature_Engineering.ipynb`` Cell 11 verbatim:
    all intermediate aggregations are computed in float64 for numerical
    precision and cast to float32 at the end.
    """
    if raw_arr.shape != (EXPECTED_TICKS, EXPECTED_RAW_FEATURES):
        raise WindowValidationError(
            code="INVALID_SHAPE",
            message=(
                f"Expected raw window shape ({EXPECTED_TICKS}, {EXPECTED_RAW_FEATURES}), "
                f"received {raw_arr.shape}."
            ),
            details={
                "expected_rows": EXPECTED_TICKS,
                "expected_columns": EXPECTED_RAW_FEATURES,
                "actual_rows": int(raw_arr.shape[0]) if raw_arr.ndim >= 1 else 0,
                "actual_columns": int(raw_arr.shape[1]) if raw_arr.ndim >= 2 else 0,
            },
        )

    # 1. Continuous & ordinal numerical features (16 x 12 = 192)
    c = raw_arr[:, _CONT_IDX].astype(np.float64, copy=False)
    c_mean = c.mean(axis=0)
    c_std = c.std(axis=0, ddof=0)
    c_min = c.min(axis=0)
    c_max = c.max(axis=0)
    c_p25, c_med, c_p75 = np.percentile(c, [25.0, 50.0, 75.0], axis=0)
    c_range = c_max - c_min
    c_first = c[0]
    c_last = c[-1]
    c_net = c_last - c_first
    c_slope = _T_SLOPE_WEIGHTS @ c

    cont_block = np.column_stack(
        [c_mean, c_std, c_min, c_max, c_p25, c_med, c_p75, c_range, c_first, c_last, c_net, c_slope]
    ).reshape(-1)

    # 2. Discrete combat/kill binary event indicators (5 x 2 = 10)
    be = raw_arr[:, _BIN_EVENT_IDX].astype(np.float64, copy=False)
    be_count = be.sum(axis=0)
    be_any = (be_count > 0.0).astype(np.float64)
    be_block = np.column_stack([be_count, be_any]).reshape(-1)

    # 3. Time-varying state & weapon binary indicators (8 x 2 = 16)
    bs = raw_arr[:, _BIN_STATE_IDX].astype(np.float64, copy=False)
    bs_ratio = bs.mean(axis=0)
    bs_any = (bs_ratio > 0.0).astype(np.float64)
    bs_block = np.column_stack([bs_ratio, bs_any]).reshape(-1)

    # 4. Window-constant map binary indicators (15 x 1 = 15)
    mp = raw_arr[0, _MAP_IDX].astype(np.float64, copy=False)

    out_f64 = np.concatenate([cont_block, be_block, bs_block, mp])
    return out_f64.astype(np.float32)


def _summarize_window_telemetry(feat_vec: np.ndarray) -> dict[str, Any]:
    """Build a concise, non-identifying summary of the validated context window."""
    idx = {name: i for i, name in enumerate(ENGINEERED_FEATURE_COLUMNS)}

    active_maps = [
        col.replace("map_", "")
        for col in MAP_INDICATOR_FEATURES
        if float(feat_vec[idx[f"{col}__is_active"]]) == 1.0
    ]
    detected_map = active_maps[0] if len(active_maps) == 1 else ("none" if not active_maps else ", ".join(active_maps))

    weapon_ratios = {
        col.replace("attacker_weapon_", ""): float(feat_vec[idx[f"{col}__active_ratio"]])
        for col in BINARY_STATE_FEATURES
        if col.startswith("attacker_weapon_")
    }
    primary_weapon = max(weapon_ratios.items(), key=lambda item: item[1])[0]
    if weapon_ratios[primary_weapon] <= 0.0:
        primary_weapon = "none"

    return {
        "ticks": EXPECTED_TICKS,
        "raw_features": EXPECTED_RAW_FEATURES,
        "engineered_features": EXPECTED_ENGINEERED_FEATURES,
        "detected_map": detected_map,
        "primary_weapon": primary_weapon,
        "shots_fired": int(round(float(feat_vec[idx["attacker_shot__active_count"]]))),
        "kills_in_window": int(round(float(feat_vec[idx["attacker_kill__active_count"]]))),
        "headshot_kill": bool(float(feat_vec[idx["is_kill_headshot__any_active"]]) > 0.0),
        "wallbang_kill": bool(float(feat_vec[idx["is_kill_wallbang__any_active"]]) > 0.0),
        "smoke_kill": bool(float(feat_vec[idx["is_kill_through_smoke__any_active"]]) > 0.0),
        "mean_attacker_vel": round(float(feat_vec[idx["attacker_vel__mean"]]), 4),
        "max_yaw_delta": round(float(feat_vec[idx["attacker_yaw_delta__max"]]), 4),
    }


def validate_and_extract_table(tbl: pa.Table) -> ValidatedWindow:
    """Strictly validate a PyArrow table against Stage 03 invariants and extract 233 features."""
    # 1. Column name presence & order checks (checked before shape so user gets actionable detail)
    actual_cols = list(tbl.column_names)
    expected_cols = list(RAW_FEATURE_COLUMNS)

    missing_cols = [c for c in expected_cols if c not in actual_cols]
    unexpected_cols = [c for c in actual_cols if c not in expected_cols]

    if missing_cols or unexpected_cols:
        raise WindowValidationError(
            code="COLUMN_SCHEMA_MISMATCH",
            message=(
                f"Parquet columns do not match the required {EXPECTED_RAW_FEATURES}-column "
                "CS2CD raw window schema."
            ),
            details={
                "expected_column_count": EXPECTED_RAW_FEATURES,
                "actual_column_count": len(actual_cols),
                "missing_columns": missing_cols[:15],
                "missing_count": len(missing_cols),
                "unexpected_columns": unexpected_cols[:15],
                "unexpected_count": len(unexpected_cols),
            },
        )

    if actual_cols != expected_cols:
        raise WindowValidationError(
            code="COLUMN_ORDER_MISMATCH",
            message=(
                "Parquet columns match in name but not in exact Stage 03 order. "
                "Provide an unmodified CS2CD raw context-window Parquet file."
            ),
            details={
                "expected_first_columns": expected_cols[:5],
                "actual_first_columns": actual_cols[:5],
            },
        )

    # 2. Row & column count check
    if tbl.num_rows != EXPECTED_TICKS or tbl.num_columns != EXPECTED_RAW_FEATURES:
        raise WindowValidationError(
            code="INVALID_ROW_COUNT",
            message=(
                f"Expected exactly {EXPECTED_TICKS} ticks x {EXPECTED_RAW_FEATURES} raw features, "
                f"received {tbl.num_rows} rows x {tbl.num_columns} columns."
            ),
            details={
                "expected_rows": EXPECTED_TICKS,
                "actual_rows": int(tbl.num_rows),
                "expected_columns": EXPECTED_RAW_FEATURES,
                "actual_columns": int(tbl.num_columns),
            },
        )

    # 3. Exact float32 Arrow type check (Stage 03 Cell 13)
    bad_dtypes = [
        {"column": field.name, "actual_type": str(field.type), "expected_type": "float"}
        for field in tbl.schema
        if not pa.types.is_float32(field.type)
    ]
    if bad_dtypes:
        raise WindowValidationError(
            code="INVALID_COLUMN_DTYPE",
            message=(
                f"All {EXPECTED_RAW_FEATURES} raw columns must be float32; "
                f"found {len(bad_dtypes)} column(s) with unexpected data types."
            ),
            details={"invalid_columns": bad_dtypes[:10], "invalid_count": len(bad_dtypes)},
        )

    # 4. Null check on Arrow buffers prior to NumPy conversion
    null_cols = [
        {"column": tbl.schema.field(j).name, "null_count": int(tbl.column(j).null_count)}
        for j in range(EXPECTED_RAW_FEATURES)
        if tbl.column(j).null_count > 0
    ]
    if null_cols:
        raise WindowValidationError(
            code="NON_FINITE_VALUES",
            message=(
                "Raw context window contains null values. Stage 03 requires zero missing values "
                "and no imputation step is fitted in the approved pipelines."
            ),
            details={"null_columns": null_cols[:10], "total_null_columns": len(null_cols)},
        )

    arr = np.column_stack(
        [tbl.column(j).to_numpy(zero_copy_only=False) for j in range(EXPECTED_RAW_FEATURES)]
    )
    if arr.dtype != np.float32:
        raise WindowValidationError(
            code="INVALID_ARRAY_DTYPE",
            message=f"Expected float32 numeric matrix, received {arr.dtype}.",
            details={"actual_dtype": str(arr.dtype)},
        )

    # 5. Strict finiteness check (Stage 03 Cell 13)
    if not np.isfinite(arr).all():
        n_nan = int(np.isnan(arr).sum())
        n_posinf = int(np.isposinf(arr).sum())
        n_neginf = int(np.isneginf(arr).sum())
        raise WindowValidationError(
            code="NON_FINITE_VALUES",
            message=(
                f"Raw context window contains non-finite values "
                f"(NaN={n_nan}, +inf={n_posinf}, -inf={n_neginf}). "
                "The approved Stage 03 pipeline rejects non-finite inputs without imputation."
            ),
            details={"nan_count": n_nan, "posinf_count": n_posinf, "neginf_count": n_neginf},
        )

    # 6. Binary & map indicator invariants (Stage 03 Cell 13)
    bin_slice = arr[:, _ALL_BINARY_IDX]
    if np.any((bin_slice != 0.0) & (bin_slice != 1.0)):
        bad_binary_cols = []
        for col_idx in _ALL_BINARY_IDX:
            col_vals = arr[:, col_idx]
            if np.any((col_vals != 0.0) & (col_vals != 1.0)):
                bad_binary_cols.append(RAW_FEATURE_COLUMNS[int(col_idx)])
        raise WindowValidationError(
            code="INVALID_BINARY_VALUES",
            message="Binary event, state, or map indicator columns contain values outside {0.0, 1.0}.",
            details={"invalid_columns": bad_binary_cols[:10]},
        )

    cmin = arr.min(axis=0)
    cmax = arr.max(axis=0)
    if np.any(cmin[_MAP_IDX] != cmax[_MAP_IDX]):
        varying_maps = [
            RAW_FEATURE_COLUMNS[int(col_idx)]
            for col_idx in _MAP_IDX
            if cmin[col_idx] != cmax[col_idx]
        ]
        raise WindowValidationError(
            code="NON_CONSTANT_MAP_INDICATOR",
            message="Map indicator columns must remain constant across all 256 ticks.",
            details={"varying_map_columns": varying_maps},
        )

    # 7. Exact Stage 03 feature extraction
    feat_vec = extract_window_features(arr)
    if feat_vec.shape != (EXPECTED_ENGINEERED_FEATURES,) or not np.isfinite(feat_vec).all():
        raise WindowValidationError(
            code="ENGINEERED_VECTOR_INVALID",
            message="Engineered 233-feature vector failed dimension or finiteness verification.",
            details={"actual_length": int(feat_vec.shape[0])},
        )

    feature_frame = pd.DataFrame([feat_vec], columns=list(ENGINEERED_FEATURE_COLUMNS))
    telemetry_summary = _summarize_window_telemetry(feat_vec)

    return ValidatedWindow(
        feature_vector=feat_vec,
        feature_frame=feature_frame,
        telemetry_summary=telemetry_summary,
    )


def validate_and_extract_parquet_bytes(payload: bytes) -> ValidatedWindow:
    """Parse raw Parquet bytes from an HTTP upload and run full Stage 03 validation."""
    if not payload:
        raise WindowValidationError(
            code="EMPTY_FILE",
            message="Uploaded file is empty.",
        )

    try:
        reader = pa.BufferReader(payload)
        tbl = pq.read_table(reader, use_threads=False, pre_buffer=False)
    except Exception as exc:
        raise WindowValidationError(
            code="INVALID_PARQUET",
            message="Uploaded file is not a valid, readable Apache Parquet file.",
            details={"parser_error": type(exc).__name__},
        ) from exc

    return validate_and_extract_table(tbl)
