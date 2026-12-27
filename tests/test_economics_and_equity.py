"""Tests for call-center economics, age/channel fairness & explainability."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _metrics() -> dict:
    return json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))


def test_economics_policies_present() -> None:
    ec = _metrics()["economics"]
    assert len(ec["policies"]) >= 7
    assert ec["policies"]["clean_irls_bayes"]["net_profit_eur"] > ec["policies"]["call_all"]["net_profit_eur"]
    assert len(ec["threshold_sweep"]) >= 10


def test_equity_axes_and_explainability() -> None:
    m = _metrics()
    assert len(m["equity"]["by_age_band"]["groups"]) == 4
    assert len(m["equity"]["by_channel"]["groups"]) == 2
    assert len(m["explainability"]["permutation_ranking"]) == 19
    assert len(m["explainability"]["case_study"]["waterfall_top10"]) >= 8
