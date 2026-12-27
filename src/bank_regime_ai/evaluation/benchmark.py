"""Triple-Mirage & Cure Ladder benchmark for UCI #222 Bank Marketing."""

from __future__ import annotations

from typing import Any

import numpy as np

from bank_regime_ai.config import CONFORMAL_ALPHA, CRM_FEATURE_NAMES
from bank_regime_ai.models.calibration import (
    IsotonicPAVACalibrator,
    PlattCalibrator,
    expected_calibration_error,
    reliability_bins,
)
from bank_regime_ai.models.conformal import SplitConformalClassifier
from bank_regime_ai.models.gbt import FastBinnedGBTClassifier
from bank_regime_ai.models.logistic import IRLSLogisticRegression
from bank_regime_ai.models.preprocessing import SignedLogRobustScaler


def roc_auc_score(y: np.ndarray, p: np.ndarray) -> float:
    pos = y == 1
    n_pos = int(np.sum(pos))
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(p)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(p) + 1, dtype=np.float64)
    sp = p[order]
    i = 0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def pr_auc_score(y: np.ndarray, p: np.ndarray) -> float:
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-p)
    ys = y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / n_pos
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    return float(np.sum((rec - rec_prev) * prec))


def eval_binary(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> dict[str, Any]:
    pred = (p >= thr).astype(np.int32)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    tpr = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    prec = tp / max(1, tp + fp)
    f1 = 2 * prec * tpr / max(1e-9, prec + tpr)
    return {
        "roc_auc": round(roc_auc_score(y, p), 4),
        "pr_auc": round(pr_auc_score(y, p), 4),
        "brier": round(float(np.mean((p - y) ** 2)), 4),
        "ece": round(expected_calibration_error(y, p), 4),
        "tpr": round(float(tpr), 4),
        "fpr": round(float(fpr), 4),
        "precision": round(float(prec), 4),
        "f1": round(float(f1), 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def run_benchmark(ds: dict[str, Any]) -> dict[str, Any]:
    Xc = ds["X_crm"]
    Xm = ds["X_macro"]
    Xl = ds["X_leak"]
    y = ds["y"]
    splits = ds["splits"]
    years = ds["years"]

    tr = splits == "train"
    ca = splits == "cal"
    te = splits == "test"
    sc_m = splits == "shift_cal"
    st_m = splits == "shift_test"

    # 1. Random-split "Kaggle mirage" benchmarks (75/25 inside 2008-2009)
    idx0809 = np.where(years <= 2009)[0]
    rng = np.random.default_rng(42)
    perm = rng.permutation(idx0809)
    rtr, rte = perm[: int(len(perm) * 0.75)], perm[int(len(perm) * 0.75) :]
    mg_rdur = FastBinnedGBTClassifier(n_estimators=60, max_depth=3, min_leaf=30).fit(Xl[rtr], y[rtr])
    p_rand_dur = mg_rdur.predict_proba(Xl[rte])
    mg_rmac = FastBinnedGBTClassifier(n_estimators=60, max_depth=3, min_leaf=30).fit(Xm[rtr], y[rtr])
    p_rand_mac = mg_rmac.predict_proba(Xm[rte])

    # 2. Chronological leaked-duration deployed at call-time (duration=0)
    mg_cdur = FastBinnedGBTClassifier(n_estimators=60, max_depth=3, min_leaf=30).fit(Xl[tr], y[tr])
    p_chrono_dur = mg_cdur.predict_proba(Xl[te])
    Xl_zero = Xl[te].copy(); Xl_zero[:, -1] = 0.0
    p_chrono_zero = mg_cdur.predict_proba(Xl_zero)

    # 3. Chronological WITH-MACRO (exposes non-stationary macro year-proxy collapse!)
    sc_m_fit = SignedLogRobustScaler().fit(Xm[tr])
    irls_mac = IRLSLogisticRegression(l2=10.0).fit(sc_m_fit.transform(Xm[tr]), y[tr])
    p_mac_irls = irls_mac.predict_proba(sc_m_fit.transform(Xm[te]))
    gbt_mac = FastBinnedGBTClassifier(n_estimators=60, max_depth=3, min_leaf=30).fit(Xm[tr], y[tr])
    p_mac_gbt = gbt_mac.predict_proba(Xm[te])

    # 4. Naive CRM heuristic
    pout_i = CRM_FEATURE_NAMES.index("poutcome_success")
    prev_i = CRM_FEATURE_NAMES.index("is_prev_contacted")
    p_heur_te = np.clip(0.08 + 0.14 * Xc[te, prev_i] + 0.45 * Xc[te, pout_i], 0.01, 0.99)

    # 5. Clean non-macro CRM IRLS L2 + Platt + PAVA
    sc = SignedLogRobustScaler().fit(Xc[tr])
    Z_tr, Z_ca, Z_te = sc.transform(Xc[tr]), sc.transform(Xc[ca]), sc.transform(Xc[te])
    irls = IRLSLogisticRegression(l2=10.0).fit(Z_tr, y[tr])
    p_irls_ca_raw = irls.predict_proba(Z_ca)
    p_irls_te_raw = irls.predict_proba(Z_te)
    platt_irls = PlattCalibrator().fit(p_irls_ca_raw, y[ca])
    pava_irls = IsotonicPAVACalibrator().fit(p_irls_ca_raw, y[ca])
    p_irls_ca = platt_irls.predict_proba(p_irls_ca_raw)
    p_irls_te = platt_irls.predict_proba(p_irls_te_raw)
    p_irls_pava_te = pava_irls.predict_proba(p_irls_te_raw)

    # 6. Clean non-macro CRM GBT + Platt + PAVA
    gbt = FastBinnedGBTClassifier(n_estimators=60, max_depth=3, min_leaf=30).fit(Xc[tr], y[tr])
    p_gbt_ca_raw = gbt.predict_proba(Xc[ca])
    p_gbt_te_raw = gbt.predict_proba(Xc[te])
    platt_gbt = PlattCalibrator().fit(p_gbt_ca_raw, y[ca])
    pava_gbt = IsotonicPAVACalibrator().fit(p_gbt_ca_raw, y[ca])
    p_gbt_ca = platt_gbt.predict_proba(p_gbt_ca_raw)
    p_gbt_te = platt_gbt.predict_proba(p_gbt_te_raw)
    p_gbt_pava_te = pava_gbt.predict_proba(p_gbt_te_raw)

    irls_eval = eval_binary(y[te], p_irls_te, 0.5)
    gbt_eval = eval_binary(y[te], p_gbt_te, 0.5)
    champ_name = "clean_crm_irls_platt" if irls_eval["pr_auc"] >= gbt_eval["pr_auc"] else "clean_crm_gbt_platt"

    if champ_name == "clean_crm_irls_platt":
        p_champ_ca, p_champ_te = p_irls_ca, p_irls_te
        cal_raw, cal_platt, cal_pava = p_irls_te_raw, p_irls_te, p_irls_pava_te
    else:
        p_champ_ca, p_champ_te = p_gbt_ca, p_gbt_te
        cal_raw, cal_platt, cal_pava = p_gbt_te_raw, p_gbt_te, p_gbt_pava_te

    models_out = {
        "random_split_leaked_duration_gbt": eval_binary(y[rte], p_rand_dur, 0.5),
        "random_split_with_macro_gbt": eval_binary(y[rte], p_rand_mac, 0.5),
        "chrono_leaked_duration_gbt": eval_binary(y[te], p_chrono_dur, 0.5),
        "chrono_leaked_deployed_zero": eval_binary(y[te], p_chrono_zero, 0.5),
        "chrono_with_macro_irls": eval_binary(y[te], p_mac_irls, 0.5),
        "chrono_with_macro_gbt": eval_binary(y[te], p_mac_gbt, 0.5),
        "prev_contact_heuristic": eval_binary(y[te], p_heur_te, 0.5),
        "clean_crm_irls_raw": eval_binary(y[te], p_irls_te_raw, 0.5),
        "clean_crm_irls_platt": irls_eval,
        "clean_crm_irls_pava": eval_binary(y[te], p_irls_pava_te, 0.5),
        "clean_crm_gbt_raw": eval_binary(y[te], p_gbt_te_raw, 0.5),
        "clean_crm_gbt_platt": gbt_eval,
        "clean_crm_gbt_pava": eval_binary(y[te], p_gbt_pava_te, 0.5),
    }

    leak_gap = {
        "random_dur_vs_clean_roc": round(models_out["random_split_leaked_duration_gbt"]["roc_auc"] - models_out[champ_name]["roc_auc"], 4),
        "macro_proxy_irls_gain_roc": round(models_out["clean_crm_irls_platt"]["roc_auc"] - models_out["chrono_with_macro_irls"]["roc_auc"], 4),
        "chrono_dur_zero_collapse_roc": round(models_out["chrono_leaked_duration_gbt"]["roc_auc"] - models_out["chrono_leaked_deployed_zero"]["roc_auc"], 4),
    }

    # 3-period rolling chronological backtest strictly on clean X_crm
    n0 = len(idx0809)
    backtest = []
    for label, s0, s1 in (("W1 (50→65%)", 0.50, 0.65), ("W2 (65→80%)", 0.65, 0.80), ("W3 (80→100%)", 0.80, 1.00)):
        btr = idx0809[: int(n0 * s0)]
        bte = idx0809[int(n0 * s0) : int(n0 * s1)]
        sc_b = SignedLogRobustScaler().fit(Xc[btr])
        mi = IRLSLogisticRegression(l2=10.0).fit(sc_b.transform(Xc[btr]), y[btr])
        mg = FastBinnedGBTClassifier(n_estimators=50, max_depth=3, min_leaf=30).fit(Xc[btr], y[btr])
        pi = mi.predict_proba(sc_b.transform(Xc[bte]))
        pg = mg.predict_proba(Xc[bte])
        backtest.append({
            "period": label,
            "train_rows": int(len(btr)),
            "test_rows": int(len(bte)),
            "test_pos_pct": round(float(np.mean(y[bte]) * 100.0), 2),
            "irls_roc": round(roc_auc_score(y[bte], pi), 4),
            "irls_pr": round(pr_auc_score(y[bte], pi), 4),
            "gbt_roc": round(roc_auc_score(y[bte], pg), 4),
            "gbt_pr": round(pr_auc_score(y[bte], pg), 4),
        })

    # Conformal 90% (Marginal vs Mondrian) on champion model
    cf_marg = SplitConformalClassifier(alpha=CONFORMAL_ALPHA, mondrian=False).fit(p_champ_ca, y[ca])
    cf_mond = SplitConformalClassifier(alpha=CONFORMAL_ALPHA, mondrian=True).fit(p_champ_ca, y[ca])
    conformal_out = {
        "model": champ_name,
        "marginal": cf_marg.evaluate(p_champ_te, y[te]),
        "mondrian": cf_mond.evaluate(p_champ_te, y[te]),
    }

    # 2010 Real Macro Regime Shift on clean CRM champion (+ GBT side-by-side)
    if champ_name == "clean_crm_irls_platt":
        p_sh_cal_raw = irls.predict_proba(sc.transform(Xc[sc_m]))
        p_sh_te_raw = irls.predict_proba(sc.transform(Xc[st_m]))
        in_dom = irls_eval
    else:
        p_sh_cal_raw = gbt.predict_proba(Xc[sc_m])
        p_sh_te_raw = gbt.predict_proba(Xc[st_m])
        in_dom = gbt_eval

    pl_sh_loc = PlattCalibrator(l2=0.1).fit(p_sh_cal_raw, y[sc_m])
    p_sh_te_loc = pl_sh_loc.predict_proba(p_sh_te_raw)
    sh_raw_ev = eval_binary(y[st_m], p_sh_te_raw, 0.5)
    sh_loc_ev = eval_binary(y[st_m], p_sh_te_loc, 0.5)
    ece_red = round((sh_raw_ev["ece"] - sh_loc_ev["ece"]) / max(1e-9, sh_raw_ev["ece"]) * 100.0, 1)

    p_sh_gbt_raw = gbt.predict_proba(Xc[st_m])
    p_sh_irls_raw = irls.predict_proba(sc.transform(Xc[st_m]))

    regime_shift = {
        "champion_model": champ_name,
        "source_period": "2008-2009 (high/falling Euribor)",
        "target_period": "2010 (post-crisis low Euribor)",
        "shift_cal_rows": int(np.sum(sc_m)),
        "shift_test_rows": int(np.sum(st_m)),
        "test_2009_pos_pct": round(float(np.mean(y[te]) * 100.0), 2),
        "test_2010_pos_pct": round(float(np.mean(y[st_m]) * 100.0), 2),
        "in_domain_2009": in_dom,
        "shift_2010_raw": sh_raw_ev,
        "shift_2010_platt_local": sh_loc_ev,
        "shift_2010_irls_roc": round(roc_auc_score(y[st_m], p_sh_irls_raw), 4),
        "shift_2010_gbt_roc": round(roc_auc_score(y[st_m], p_sh_gbt_raw), 4),
        "ece_reduction_pct": ece_red,
    }

    return {
        "champion_model": champ_name,
        "models": models_out,
        "leakage_gap": leak_gap,
        "backtest_3period": backtest,
        "calibration_curves": {
            "raw": reliability_bins(y[te], cal_raw, n_bins=10, min_count=10),
            "platt": reliability_bins(y[te], cal_platt, n_bins=10, min_count=10),
            "pava": reliability_bins(y[te], cal_pava, n_bins=10, min_count=10),
        },
        "conformal": conformal_out,
        "regime_shift_2010": regime_shift,
        "_artifacts": {
            "scaler": sc, "irls": irls, "platt_irls": platt_irls,
            "gbt": gbt, "platt_gbt": platt_gbt, "cf_mond": cf_mond,
            "p_heur_te": p_heur_te,
            "p_irls_ca": p_irls_ca, "p_irls_te": p_irls_te,
            "p_gbt_ca": p_gbt_ca, "p_gbt_te": p_gbt_te,
            "p_champ_ca": p_champ_ca, "p_champ_te": p_champ_te,
            "train_medians": np.median(Xc[tr], axis=0).tolist(),
        },
    }
