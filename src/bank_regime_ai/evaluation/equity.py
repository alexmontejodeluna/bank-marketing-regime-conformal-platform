"""4-age-band & channel fairness audit with Equal-FPR mitigation."""

from __future__ import annotations

from typing import Any

import numpy as np

from bank_regime_ai.config import AGE_BANDS, BAYES_THRESHOLD, CHANNELS
from bank_regime_ai.evaluation.benchmark import roc_auc_score


def _audit_axis(
    groups: tuple[str, ...],
    y_cal: np.ndarray, p_cal: np.ndarray, g_cal: np.ndarray,
    y_te: np.ndarray, p_te: np.ndarray, g_te: np.ndarray,
    thr: float,
) -> dict[str, Any]:
    target_fpr = float(np.mean(p_cal[y_cal == 0] >= thr))
    rows, raw_f, mit_f = [], [], []
    for gv in groups:
        mc, mt = g_cal == gv, g_te == gv
        if not np.any(mt):
            continue
        neg_cal = p_cal[mc & (y_cal == 0)]
        t_g = float(np.quantile(neg_cal, np.clip(1.0 - target_fpr, 0.01, 0.99))) if neg_cal.size else thr
        pr, pm, yt = p_te[mt] >= thr, p_te[mt] >= t_g, y_te[mt]
        rf = float(np.mean(pr[yt == 0]) * 100.0) if np.any(yt == 0) else 0.0
        rt = float(np.mean(pr[yt == 1]) * 100.0) if np.any(yt == 1) else 0.0
        mf = float(np.mean(pm[yt == 0]) * 100.0) if np.any(yt == 0) else 0.0
        mtpr = float(np.mean(pm[yt == 1]) * 100.0) if np.any(yt == 1) else 0.0
        raw_f.append(rf); mit_f.append(mf)
        rows.append({
            "group": gv,
            "test_rows": int(np.sum(mt)),
            "sub_rate_pct": round(float(np.mean(yt) * 100.0), 2),
            "roc_auc": round(roc_auc_score(yt, p_te[mt]), 4),
            "raw_fpr_pct": round(rf, 2), "raw_tpr_pct": round(rt, 2),
            "mit_fpr_pct": round(mf, 2), "mit_tpr_pct": round(mtpr, 2),
            "equal_fpr_threshold": round(t_g, 4),
        })
    rd = round(max(raw_f) - min(raw_f), 2) if raw_f else 0.0
    md = round(max(mit_f) - min(mit_f), 2) if mit_f else 0.0
    return {
        "target_cal_fpr_pct": round(target_fpr * 100.0, 2),
        "raw_delta_fpr_pp": rd, "raw_verdict": "PASS" if rd <= 10.0 else "FAIL",
        "mit_delta_fpr_pp": md, "mit_verdict": "PASS" if md <= 10.0 else "FAIL",
        "groups": rows,
    }


def evaluate_equity(
    y_cal: np.ndarray, p_cal: np.ndarray, ab_cal: np.ndarray, ch_cal: np.ndarray,
    y_te: np.ndarray, p_te: np.ndarray, ab_te: np.ndarray, ch_te: np.ndarray,
) -> dict[str, Any]:
    return {
        "bayes_threshold": round(BAYES_THRESHOLD, 4),
        "by_age_band": _audit_axis(AGE_BANDS, y_cal, p_cal, ab_cal, y_te, p_te, ab_te, BAYES_THRESHOLD),
        "by_channel": _audit_axis(CHANNELS, y_cal, p_cal, ch_cal, y_te, p_te, ch_te, BAYES_THRESHOLD),
    }
