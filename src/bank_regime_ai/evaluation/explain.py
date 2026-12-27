"""Global permutation importance on champion model & local log-odds waterfall."""

from __future__ import annotations

from typing import Any

import numpy as np

from bank_regime_ai.config import FEATURE_NAMES
from bank_regime_ai.evaluation.benchmark import roc_auc_score


def compute_explainability(
    X_te: np.ndarray, y_te: np.ndarray, ab_te: np.ndarray, lead_ids_te: list[str],
    champ_name: str, gbt: Any, platt_gbt: Any, scaler: Any, irls: Any, platt_irls: Any,
    p_champ_te: np.ndarray, p_gbt_te: np.ndarray, p_irls_te: np.ndarray, seed: int = 2026,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    base_roc = roc_auc_score(y_te, p_champ_te)
    ranking = []
    for j, name in enumerate(FEATURE_NAMES):
        Xp = X_te.copy()
        Xp[:, j] = rng.permutation(Xp[:, j])
        if champ_name == "clean_crm_irls_platt":
            pp = platt_irls.predict_proba(irls.predict_proba(scaler.transform(Xp)))
        else:
            pp = platt_gbt.predict_proba(gbt.predict_proba(Xp))
        ranking.append({"feature": name, "roc_auc_drop": round(float(max(0.0, base_roc - roc_auc_score(y_te, pp))), 5)})
    ranking.sort(key=lambda r: r["roc_auc_drop"], reverse=True)

    pos = np.where((y_te == 1) & (p_champ_te >= 0.25) & (p_champ_te <= 0.85))[0]
    idx = int(pos[0]) if pos.size else int(np.where(y_te == 1)[0][0])
    z_row = scaler.transform(X_te[idx : idx + 1])[0]
    contrib = irls.explain_row(z_row)
    wf = [
        {"feature": FEATURE_NAMES[j], "raw_value": round(float(X_te[idx, j]), 3), "log_odds": round(float(contrib[j]), 4)}
        for j in range(len(FEATURE_NAMES))
    ]
    wf.sort(key=lambda r: abs(r["log_odds"]), reverse=True)

    return {
        "champion_model": champ_name,
        "sample_size": int(len(y_te)),
        "baseline_roc_auc": round(float(base_roc), 4),
        "permutation_ranking": ranking,
        "case_study": {
            "lead_id": lead_ids_te[idx],
            "age_band": str(ab_te[idx]),
            "actual_subscribed": int(y_te[idx]),
            "champ_prob": round(float(p_champ_te[idx]), 4),
            "gbt_platt_prob": round(float(p_gbt_te[idx]), 4),
            "irls_prob": round(float(p_irls_te[idx]), 4),
            "waterfall_top10": wf[:10],
            "features": {FEATURE_NAMES[j]: round(float(X_te[idx, j]), 4) for j in range(len(FEATURE_NAMES))},
        },
    }
