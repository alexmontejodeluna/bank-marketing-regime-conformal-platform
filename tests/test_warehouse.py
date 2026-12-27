"""Offline tests for Medallion SQLite ETL using the 180-row real UCI #222 slice."""

from pathlib import Path

from bank_regime_ai.config import SLICE_CSV_REL
from bank_regime_ai.data.loader import build_warehouse

ROOT = Path(__file__).resolve().parents[1]


def test_offline_slice_warehouse_and_assertions(tmp_path: Path) -> None:
    ds = build_warehouse(ROOT / SLICE_CSV_REL, tmp_path / "wh.sqlite")
    assert ds["summary"]["synthetic_rows"] == 0
    assert ds["summary"]["silver_clean_rows"] == len(ds["y"])
    assert len(ds["sql_assertions"]) == 8
    assert all(a["passed"] for a in ds["sql_assertions"])


def test_temporal_splits_have_no_leakage(tmp_path: Path) -> None:
    ds = build_warehouse(ROOT / SLICE_CSV_REL, tmp_path / "wh2.sqlite")
    sp, seq = ds["splits"], ds["row_seqs"]
    assert seq[sp == "train"].max() < seq[sp == "cal"].min()
    assert seq[sp == "cal"].max() < seq[sp == "test"].min()
    assert seq[sp == "test"].max() < seq[sp == "shift_cal"].min()


def test_duration_and_macro_excluded_from_clean_crm(tmp_path: Path) -> None:
    ds = build_warehouse(ROOT / SLICE_CSV_REL, tmp_path / "wh3.sqlite")
    assert "duration" not in ds["summary"]["feature_names"]
    assert "euribor3m" not in ds["summary"]["feature_names"]
    assert "duration" in ds["summary"]["leaked_feature_names"]
    assert ds["X_crm"].shape[1] == 19 and ds["X_macro"].shape[1] == 24 and ds["X_leak"].shape[1] == 25
