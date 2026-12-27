"""Tests on saved metrics: full UCI #222 integrity, leakage mirage, backtest & 2010 shift."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _metrics() -> dict:
    return json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))


def test_full_real_uci222_assertions() -> None:
    m = _metrics()
    assert m["dataset"]["synthetic_rows"] == 0
    assert m["dataset"]["raw_rows"] == 41188
    assert m["dataset"]["quarantined_duplicates"] == 12
    assert all(a["passed"] for a in m["sql_assertions"])


def test_double_mirage_and_macro_cure() -> None:
    bm = _metrics()["benchmark"]
    rand_dur = bm["models"]["random_split_leaked_duration_gbt"]["roc_auc"]
    mac_irls = bm["models"]["chrono_with_macro_irls"]["roc_auc"]
    crm_irls = bm["models"]["clean_crm_irls_platt"]["roc_auc"]
    assert rand_dur > 0.90
    assert crm_irls - mac_irls > 0.15


def test_backtest_and_conformal_present() -> None:
    bm = _metrics()["benchmark"]
    assert len(bm["backtest_3period"]) == 3
    assert bm["conformal"]["mondrian"]["target_coverage"] == 0.9
    assert bm["conformal"]["mondrian"]["coverage_y1"] > bm["conformal"]["marginal"]["coverage_y1"] + 0.15
    assert bm["conformal"]["mondrian"]["empty_set_pct"] == 0.0


def test_shift_2010_present() -> None:
    sh = _metrics()["benchmark"]["regime_shift_2010"]
    assert sh["shift_test_rows"] > 1000
    assert sh["test_2010_pos_pct"] > sh["test_2009_pos_pct"]
