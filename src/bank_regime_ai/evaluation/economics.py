"""Illustrative call-center ROI economics (€8 call, €180 deposit LTV, €3 HITL triage)."""

from __future__ import annotations

from typing import Any

import numpy as np

from bank_regime_ai.config import BAYES_THRESHOLD, CALL_COST_EUR, DEPOSIT_LTV_EUR, HITL_REVIEW_COST_EUR


def _eval_pol(name: str, y: np.ndarray, call_mask: np.ndarray, hitl_mask: np.ndarray | None = None) -> dict[str, Any]:
    if hitl_mask is None:
        hitl_mask = np.zeros(len(y), dtype=bool)
    direct = call_mask & (~hitl_mask)
    calls = int(np.sum(direct))
    conv = float(np.sum(direct & (y == 1)))

    # Supervisor HITL triage on ambiguous leads: calls 70% of true positives, skips 65% of negatives
    h_pos = float(np.sum(hitl_mask & (y == 1)))
    h_neg = float(np.sum(hitl_mask & (y == 0)))
    h_calls = 0.70 * h_pos + 0.35 * h_neg
    conv += 0.70 * h_pos
    n_hitl = int(np.sum(hitl_mask))

    revenue = conv * DEPOSIT_LTV_EUR
    cost = (calls + h_calls) * CALL_COST_EUR + n_hitl * HITL_REVIEW_COST_EUR
    profit = revenue - cost
    roi_pct = (profit / max(1.0, cost) * 100.0) if cost > 0 else 0.0
    total_pos = max(1.0, float(np.sum(y == 1)))

    return {
        "policy": name,
        "calls_placed": round(calls + h_calls, 1),
        "conversions": round(conv, 1),
        "capture_pct": round(conv / total_pos * 100.0, 2),
        "hitl_reviewed": n_hitl,
        "revenue_eur": round(revenue, 2),
        "cost_eur": round(cost, 2),
        "net_profit_eur": round(profit, 2),
        "roi_pct": round(roi_pct, 1),
    }


def evaluate_economics(
    y_te: np.ndarray,
    p_heur: np.ndarray,
    p_irls: np.ndarray,
    p_gbt: np.ndarray,
    p_champ: np.ndarray,
    i0: np.ndarray,
    i1: np.ndarray,
    seed: int = 2026,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    rand20 = np.zeros(len(y_te), dtype=bool)
    rand20[rng.choice(len(y_te), size=int(len(y_te) * 0.20), replace=False)] = True

    pols = {
        "no_campaign": _eval_pol("no_campaign", y_te, np.zeros(len(y_te), dtype=bool)),
        "call_all": _eval_pol("call_all", y_te, np.ones(len(y_te), dtype=bool)),
        "random_20pct": _eval_pol("random_20pct", y_te, rand20),
        "prev_contact_rule": _eval_pol("prev_contact_rule", y_te, p_heur >= 0.15),
        "clean_gbt_thr_050": _eval_pol("clean_gbt_thr_050", y_te, p_gbt >= 0.50),
        "clean_irls_bayes": _eval_pol("clean_irls_bayes", y_te, p_irls >= BAYES_THRESHOLD),
        "clean_gbt_bayes": _eval_pol("clean_gbt_bayes", y_te, p_gbt >= BAYES_THRESHOLD),
        "mondrian_hitl": _eval_pol("mondrian_hitl", y_te, p_champ >= BAYES_THRESHOLD, i0 & i1),
    }

    sweep = []
    for thr in np.linspace(0.02, 0.55, 14):
        r = _eval_pol("sweep", y_te, p_champ >= float(thr))
        sweep.append({"threshold": round(float(thr), 4), "net_profit_eur": r["net_profit_eur"], "capture_pct": r["capture_pct"]})

    return {
        "disclaimer": (
            f"Tarifas comerciales ilustrativas para docencia: llamada €{int(CALL_COST_EUR)}, "
            f"LTV depósito €{int(DEPOSIT_LTV_EUR)} (break-even Bayes p*={BAYES_THRESHOLD:.4f}), "
            f"revisión supervisor HITL €{int(HITL_REVIEW_COST_EUR)}."
        ),
        "assumptions": {
            "call_cost_eur": CALL_COST_EUR,
            "deposit_ltv_eur": DEPOSIT_LTV_EUR,
            "hitl_cost_eur": HITL_REVIEW_COST_EUR,
            "bayes_threshold": round(BAYES_THRESHOLD, 4),
            "test_leads": int(len(y_te)),
            "test_subscribers": int(np.sum(y_te == 1)),
        },
        "policies": pols,
        "threshold_sweep": sweep,
    }
