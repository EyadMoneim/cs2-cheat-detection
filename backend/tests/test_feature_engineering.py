"""Verification tests for the approved Stage 03 feature engineering module."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.features.stage03_window_features import (
    ENGINEERED_FEATURE_COLUMNS,
    EXPECTED_ENGINEERED_FEATURES,
    EXPECTED_RAW_FEATURES,
    EXPECTED_TICKS,
    RAW_FEATURE_COLUMNS,
    WindowValidationError,
    validate_and_extract_parquet_bytes,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_PARQUET = PROJECT_ROOT / "data" / "processed" / "cdata_window_features.parquet"


def _make_synthetic_valid_df() -> pd.DataFrame:
    rng = np.random.default_rng(1234)
    data: dict[str, np.ndarray] = {}
    for col in RAW_FEATURE_COLUMNS:
        if col.startswith("map_"):
            data[col] = np.full(EXPECTED_TICKS, 1.0 if col == "map_dust2" else 0.0, dtype=np.float32)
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
            if col == "attacker_weapon_auto_rifle":
                vals[:] = 1.0
            elif col in {"attacker_shot", "attacker_kill"}:
                vals[200] = 1.0
            data[col] = vals
        elif col == "victim_noise":
            data[col] = rng.choice(np.array([0.0, 0.5, 1.0], dtype=np.float32), size=EXPECTED_TICKS)
        else:
            data[col] = rng.uniform(0.0, 1.0, size=EXPECTED_TICKS).astype(np.float32)
    return pd.DataFrame(data)


def _df_to_parquet_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, buf)
    return buf.getvalue()


def test_stage03_matches_approved_processed_parquet_bit_for_bit() -> None:
    """Compare backend Stage 03 output against data/processed/cdata_window_features.parquet."""
    if not PROCESSED_PARQUET.is_file():
        pytest.skip("Processed Stage 03 parquet not present in workspace.")

    df = pd.read_parquet(PROCESSED_PARQUET)
    # Sample train/val windows from both classes (never touch test split)
    subset = pd.concat(
        [
            df[(df["split"] == "train") & (df["label"] == 1)].head(3),
            df[(df["split"] == "train") & (df["label"] == 0)].head(3),
            df[(df["split"] == "val") & (df["label"] == 1)].head(2),
            df[(df["split"] == "val") & (df["label"] == 0)].head(2),
        ],
        ignore_index=True,
    )

    checked = 0
    for _, row in subset.iterrows():
        raw_path = Path(str(row["filepath"]))
        if not raw_path.is_file():
            continue
        validated = validate_and_extract_parquet_bytes(raw_path.read_bytes())
        expected = row[list(ENGINEERED_FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
        assert validated.feature_vector.shape == (EXPECTED_ENGINEERED_FEATURES,)
        assert np.array_equal(validated.feature_vector, expected)
        checked += 1

    if checked == 0:
        pytest.skip("Raw dataset files referenced by manifest are not mounted on this machine.")
    assert checked >= 4


def test_rejects_wrong_row_count() -> None:
    df = _make_synthetic_valid_df().iloc[:128].copy()
    with pytest.raises(WindowValidationError) as exc_info:
        validate_and_extract_parquet_bytes(_df_to_parquet_bytes(df))
    assert exc_info.value.code == "INVALID_ROW_COUNT"


def test_rejects_missing_and_unexpected_columns() -> None:
    df = _make_synthetic_valid_df().drop(columns=["attacker_vel"])
    df["extra_col"] = np.float32(0.0)
    with pytest.raises(WindowValidationError) as exc_info:
        validate_and_extract_parquet_bytes(_df_to_parquet_bytes(df))
    assert exc_info.value.code == "COLUMN_SCHEMA_MISMATCH"
    assert "attacker_vel" in exc_info.value.details["missing_columns"]
    assert "extra_col" in exc_info.value.details["unexpected_columns"]


def test_rejects_reordered_columns() -> None:
    df = _make_synthetic_valid_df()
    cols = list(df.columns)
    cols[0], cols[1] = cols[1], cols[0]
    with pytest.raises(WindowValidationError) as exc_info:
        validate_and_extract_parquet_bytes(_df_to_parquet_bytes(df[cols]))
    assert exc_info.value.code == "COLUMN_ORDER_MISMATCH"


def test_rejects_non_float32_column() -> None:
    df = _make_synthetic_valid_df()
    df["attacker_vel"] = df["attacker_vel"].astype(np.float64)
    with pytest.raises(WindowValidationError) as exc_info:
        validate_and_extract_parquet_bytes(_df_to_parquet_bytes(df))
    assert exc_info.value.code == "INVALID_COLUMN_DTYPE"


def test_rejects_nan_and_inf() -> None:
    df = _make_synthetic_valid_df()
    df.loc[10, "attacker_vel"] = np.float32(np.nan)
    with pytest.raises(WindowValidationError) as exc_info:
        validate_and_extract_parquet_bytes(_df_to_parquet_bytes(df))
    assert exc_info.value.code == "NON_FINITE_VALUES"

    df2 = _make_synthetic_valid_df()
    df2.loc[15, "attacker_pitch"] = np.float32(np.inf)
    with pytest.raises(WindowValidationError) as exc_info2:
        validate_and_extract_parquet_bytes(_df_to_parquet_bytes(df2))
    assert exc_info2.value.code == "NON_FINITE_VALUES"


def test_rejects_non_binary_and_non_constant_map() -> None:
    df = _make_synthetic_valid_df()
    df.loc[5, "attacker_shot"] = np.float32(0.5)
    with pytest.raises(WindowValidationError) as exc_info:
        validate_and_extract_parquet_bytes(_df_to_parquet_bytes(df))
    assert exc_info.value.code == "INVALID_BINARY_VALUES"

    df2 = _make_synthetic_valid_df()
    df2.loc[0, "map_dust2"] = np.float32(0.0)
    with pytest.raises(WindowValidationError) as exc_info2:
        validate_and_extract_parquet_bytes(_df_to_parquet_bytes(df2))
    assert exc_info2.value.code == "NON_CONSTANT_MAP_INDICATOR"
