"""Generate 3 publication-grade 4-panel PNG charts for UCI #222 Bank Marketing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#F8FAFC",
    "axes.edgecolor": "#CBD5E1",
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
})

BLUE, TEAL, AMBER, RED, SLATE, PURPLE = "#1D4ED8", "#0F766E", "#D97706", "#DC2626", "#475569", "#6D28D9"


def generate_charts(metrics: dict[str, Any], assets_dir: Path) -> list[str]:
    assets_dir.mkdir(parents=True, exist_ok=True)
    bm, ec, eq, ex = metrics["benchmark"], metrics["economics"], metrics["equity"], metrics["explainability"]

    # ── Chart 1: Triple-Mirage & Cure Ladder, Regime Shift & Call-Center ROI ──
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), dpi=160)
    fig.suptitle(
        "UCI #222 Bank Marketing (41,188 Real Rows): Double Mirage & Macro-Proxy Cure",
        fontsize=12.5, fontweight="bold", y=0.975,
    )

    ax = axes[0, 0]
    keys = ["random_split_leaked_duration_gbt", "random_split_with_macro_gbt", "chrono_with_macro_irls", "clean_crm_gbt_platt", "clean_crm_irls_platt"]
    labs = ["Random+\nDuration", "Random+\nMacro", "Chrono+Macro\nIRLS", "Chrono CRM\nGBT+Platt", "Chrono CRM\nIRLS+Platt"]
    x = np.arange(len(keys)); w = 0.36
    b1 = ax.bar(x - w / 2, [bm["models"][k]["roc_auc"] for k in keys], w, color=BLUE, label="ROC-AUC")
    b2 = ax.bar(x + w / 2, [bm["models"][k]["pr_auc"] for k in keys], w, color=TEAL, label="PR-AUC")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.3f}", ha="center", fontsize=6.7, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=7.6)
    ax.set_ylim(0, 1.18); ax.set_title("A. Double-Mirage & Cure Ladder (0% Synthetic)")
    ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", fontsize=7.6); ax.grid(axis="y")

    ax = axes[0, 1]
    ys = metrics["dataset"]["year_breakdown"]
    xl = [f"{r['year']}\n(n={r['rows']:,})" for r in ys]
    rates = [r["sub_rate_pct"] for r in ys]
    b = ax.bar(np.arange(len(ys)), rates, color=[BLUE, AMBER, RED], width=0.52)
    for bar, r in zip(b, ys):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, f"{r['sub_rate_pct']:.1f}%\nEuribor {r['euribor_min']:.2f}–{r['euribor_max']:.2f}", ha="center", fontsize=7.6, fontweight="bold")
    ax.set_xticks(np.arange(len(ys))); ax.set_xticklabels(xl, fontsize=8.4)
    ax.set_ylim(0, max(rates) + 16); ax.set_ylabel("Term-Deposit Subscription Rate (%)")
    ax.set_title("B. Real Macro Regime Shift (2008 → 2010)")
    ax.grid(axis="y")

    ax = axes[1, 0]
    pkeys = ["call_all", "random_20pct", "prev_contact_rule", "clean_gbt_thr_050", "clean_gbt_bayes", "clean_irls_bayes", "mondrian_hitl"]
    plabs = ["Call All", "Random 20%", "Prev-Contact", "GBT @0.50", "GBT Bayes", "IRLS Bayes", "Mondrian+HITL"]
    profs = [ec["policies"][k]["net_profit_eur"] / 1000.0 for k in pkeys]
    pcols = [RED if v < 0 else (TEAL if k in ("clean_irls_bayes", "mondrian_hitl") else BLUE) for k, v in zip(pkeys, profs)]
    bars = ax.barh(plabs, profs, color=pcols, height=0.62)
    mn, mx = min(0.0, min(profs)), max(0.0, max(profs))
    span = max(15.0, mx - mn)
    for bar, v in zip(bars, profs):
        off = span * 0.02 if v >= 0 else -span * 0.02
        ax.text(v + off, bar.get_y() + bar.get_height() / 2, f"€{v:,.1f}k", va="center", ha="left" if v >= 0 else "right", fontsize=7.5, fontweight="bold")
    ax.axvline(0, color="#334155", linewidth=1.0); ax.invert_yaxis()
    ax.set_xlim(mn - span * 0.25, mx + span * 0.25)
    ax.set_xlabel("Illustrative Net Profit (€k, €38 call / €180 LTV)")
    ax.set_title("C. Call-Center Campaign Net Profit (2009 Holdout)")
    ax.grid(axis="x")

    ax = axes[1, 1]
    sw = ec["threshold_sweep"]
    thrs = [r["threshold"] for r in sw]
    sp = [r["net_profit_eur"] / 1000.0 for r in sw]
    sc = [r["capture_pct"] for r in sw]
    l1 = ax.plot(thrs, sp, color=BLUE, marker="o", markersize=4, linewidth=2, label="Net Profit (€k)")
    ax.axvline(ec["assumptions"]["bayes_threshold"], color=PURPLE, linestyle="--", linewidth=1.2, label=f"Bayes p*={ec['assumptions']['bayes_threshold']:.3f}")
    ax.axhline(0, color="#94A3B8", linestyle=":", linewidth=1.0)
    ax.set_xlabel("Decision Threshold"); ax.set_ylabel("Net Profit (€k)", color=BLUE)
    ax2 = ax.twinx(); ax2.spines["top"].set_visible(False)
    l2 = ax2.plot(thrs, sc, color=TEAL, marker="s", markersize=4, linewidth=2, label="Capture %")
    ax2.set_ylabel("Subscriber Capture (%)", color=TEAL); ax2.set_ylim(0, 108)
    ax.legend(l1 + l2 + [ax.lines[1]], [l.get_label() for l in l1 + l2] + [f"Bayes p*={ec['assumptions']['bayes_threshold']:.3f}"], loc="upper right", fontsize=7.4, frameon=True, facecolor="white")
    ax.set_title("D. Profit vs Capture Threshold Sweep")
    ax.grid(True)

    plt.tight_layout(rect=[0, 0.01, 1, 0.945])
    c1 = "bank_leakage_and_roi.png"
    fig.savefig(assets_dir / c1, dpi=160); plt.close(fig)

    # ── Chart 2: Champion Calibration, Backtest, Mondrian 90% & 2010 Shift ──
    champ_base = bm["champion_model"].replace("_platt", "")
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), dpi=160)
    fig.suptitle(
        f"Bank Marketing Reliability ({bm['champion_model'].replace('clean_crm_','').upper()}): Calibration, Backtest, Mondrian & 2010 Shift",
        fontsize=12.0, fontweight="bold", y=0.975,
    )

    ax = axes[0, 0]
    ax.plot([0, 1], [0, 1], "--", color="#64748B", linewidth=1.1, label="Perfect")
    for suffix, name, col, lbl in [("_raw", "raw", RED, "Raw"), ("_platt", "platt", BLUE, "Platt"), ("_pava", "pava", TEAL, "PAVA")]:
        bins = bm["calibration_curves"][name]
        if bins:
            ece = bm["models"][champ_base + suffix]["ece"]
            ax.plot([b["mean_pred"] for b in bins], [b["empirical_rate"] for b in bins], marker="o", linewidth=1.8, color=col, label=f"{lbl} (ECE {ece:.4f})")
    ax.set_xlabel("Predicted Probability (uniform bins)"); ax.set_ylabel("Empirical Subscription Rate")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.05); ax.set_title("A. Reliability Diagram (2009 Holdout)")
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white"); ax.grid(True)

    ax = axes[0, 1]
    bt = bm["backtest_3period"]
    xp = np.arange(len(bt))
    ax.plot(xp, [r["irls_roc"] for r in bt], marker="o", linewidth=2.2, color=BLUE, label="CRM IRLS ROC")
    ax.plot(xp, [r["gbt_roc"] for r in bt], marker="s", linewidth=2.2, color=TEAL, label="CRM GBT ROC")
    ax.plot(xp, [r["irls_pr"] for r in bt], marker="^", linewidth=2.0, linestyle="--", color=AMBER, label="CRM IRLS PR")
    for i, r in enumerate(bt):
        dy = 0.025 if r["irls_roc"] >= r["gbt_roc"] else -0.048
        ax.text(i, r["irls_roc"] + dy, f"{r['irls_roc']:.3f}", ha="center", fontsize=7.6, color=BLUE, fontweight="bold")
        dpy = 0.032 if r["irls_pr"] < 0.08 else -0.048
        ax.text(i, r["irls_pr"] + dpy, f"{r['irls_pr']:.3f}", ha="center", fontsize=7.4, color=AMBER, fontweight="bold")
    ax.set_xticks(xp); ax.set_xticklabels([r["period"] for r in bt], fontsize=8.2)
    ax.set_ylim(0.0, 1.02); ax.set_title("B. 3-Period Clean CRM Backtest (2008–2009)")
    ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.8); ax.grid(True)

    ax = axes[1, 0]
    cm, cd = bm["conformal"]["marginal"], bm["conformal"]["mondrian"]
    xc = np.arange(3)
    b1 = ax.bar(xc - 0.18, [cm["coverage_y0"] * 100, cm["coverage_y1"] * 100, cm["abstain_hitl_pct"]], 0.36, color=AMBER, label="Marginal")
    b2 = ax.bar(xc + 0.18, [cd["coverage_y0"] * 100, cd["coverage_y1"] * 100, cd["abstain_hitl_pct"]], 0.36, color=TEAL, label="Mondrian (Class-Cond.)")
    ax.axhline(90.0, color=RED, linestyle="--", linewidth=1.2, label="90% Target")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", fontsize=7.5, fontweight="bold")
    ax.set_xticks(xc); ax.set_xticklabels(["Coverage y=0\n(No)", "Coverage y=1\n(Subscribed)", "HITL Abstain\n(% Leads)"])
    ax.set_ylim(0, 120); ax.set_title("C. Split Conformal Prediction (α=0.10)")
    ax.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white"); ax.grid(axis="y")

    ax = axes[1, 1]
    sh = bm["regime_shift_2010"]
    ecv = [sh["in_domain_2009"]["ece"], sh["shift_2010_raw"]["ece"], sh["shift_2010_platt_local"]["ece"]]
    rcv = [sh["in_domain_2009"]["roc_auc"], sh["shift_2010_raw"]["roc_auc"], sh["shift_2010_platt_local"]["roc_auc"]]
    b = ax.bar(np.arange(3), ecv, color=[BLUE, RED, TEAL], width=0.55)
    for i, bar in enumerate(b):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008, f"ECE {ecv[i]:.4f}\nROC {rcv[i]:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(np.arange(3)); ax.set_xticklabels([f"2009 In-Domain\n(base {sh['test_2009_pos_pct']:.1f}%)", f"2010 Raw\n(base {sh['test_2010_pos_pct']:.1f}%)", "2010 + Local\nPlatt"], fontsize=8.0)
    ax.set_ylim(0, max(ecv) * 1.42 + 0.03)
    sgn = "−" if sh["ece_reduction_pct"] >= 0 else "+"
    ax.set_title(f"D. 2010 Macro Shift Recalibration (ECE {sgn}{abs(sh['ece_reduction_pct']):.1f}%)")
    ax.grid(axis="y")

    plt.tight_layout(rect=[0, 0.01, 1, 0.945])
    c2 = "bank_conformal_and_2010_shift.png"
    fig.savefig(assets_dir / c2, dpi=160); plt.close(fig)

    # ── Chart 3: Age-Band & Channel Fairness + Explainability ──
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), dpi=160)
    fig.suptitle(
        "Bank Marketing Governance: Age/Channel Fairness (Equal-FPR) & Explainability",
        fontsize=12.5, fontweight="bold", y=0.975,
    )

    ab = eq["by_age_band"]
    ax = axes[0, 0]
    g = ab["groups"]; xa = np.arange(len(g))
    b1 = ax.bar(xa - 0.19, [r["raw_fpr_pct"] for r in g], 0.36, color=RED, label=f"Global Bayes (Δ{ab['raw_delta_fpr_pp']}pp {ab['raw_verdict']})")
    b2 = ax.bar(xa + 0.19, [r["mit_fpr_pct"] for r in g], 0.36, color=TEAL, label=f"Equal-FPR (Δ{ab['mit_delta_fpr_pp']}pp {ab['mit_verdict']})")
    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, f"{bar.get_height():.1f}%", ha="center", fontsize=7.4, fontweight="bold")
    ax.set_xticks(xa); ax.set_xticklabels([r["group"] for r in g], fontsize=8.5)
    ax.set_ylim(0, max(max(r["raw_fpr_pct"] for r in g), max(r["mit_fpr_pct"] for r in g)) + 26)
    ax.set_ylabel("False Positive Rate (%)"); ax.set_title("A. Age-Band FPR Mitigation")
    ax.legend(loc="upper center", ncol=1, fontsize=7.4, frameon=True, facecolor="white"); ax.grid(axis="y")

    ch = eq["by_channel"]
    ax = axes[0, 1]
    gc = ch["groups"]; xc = np.arange(len(gc))
    b1 = ax.bar(xc - 0.19, [r["raw_fpr_pct"] for r in gc], 0.36, color=RED, label=f"Global Bayes (Δ{ch['raw_delta_fpr_pp']}pp {ch['raw_verdict']})")
    b2 = ax.bar(xc + 0.19, [r["mit_fpr_pct"] for r in gc], 0.36, color=TEAL, label=f"Equal-FPR (Δ{ch['mit_delta_fpr_pp']}pp {ch['mit_verdict']})")
    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, f"{bar.get_height():.1f}%", ha="center", fontsize=7.6, fontweight="bold")
    ax.set_xticks(xc); ax.set_xticklabels([r["group"] for r in gc], fontsize=8.8)
    ax.set_ylim(0, max(max(r["raw_fpr_pct"] for r in gc), max(r["mit_fpr_pct"] for r in gc)) + 26)
    ax.set_ylabel("False Positive Rate (%)"); ax.set_title("B. Channel FPR Mitigation (Cellular vs Telephone)")
    ax.legend(loc="upper center", ncol=1, fontsize=7.4, frameon=True, facecolor="white"); ax.grid(axis="y")

    ax = axes[1, 0]
    perm = ex["permutation_ranking"][:10]
    bars = ax.barh([r["feature"] for r in perm], [r["roc_auc_drop"] for r in perm], color=BLUE, height=0.65)
    mxp = max(r["roc_auc_drop"] for r in perm) if perm else 0.05
    for bar, r in zip(bars, perm):
        ax.text(r["roc_auc_drop"] + mxp * 0.015, bar.get_y() + bar.get_height() / 2, f"{r['roc_auc_drop']:.4f}", va="center", fontsize=7.4, fontweight="bold")
    ax.invert_yaxis(); ax.set_xlim(0, mxp * 1.28)
    ax.set_xlabel("ROC-AUC Drop on Permutation")
    ax.set_title(f"C. Global Permutation Importance (n={ex['sample_size']:,})")
    ax.grid(axis="x")

    ax = axes[1, 1]
    cs = ex["case_study"]
    wf = cs["waterfall_top10"][:8]
    wv = [r["log_odds"] for r in wf]
    bars = ax.barh([r["feature"] for r in wf], wv, color=[RED if v >= 0 else TEAL for v in wv], height=0.62)
    lim = max(0.5, max(abs(v) for v in wv) * 1.32)
    for bar, v in zip(bars, wv):
        off = lim * 0.02 if v >= 0 else -lim * 0.02
        ax.text(v + off, bar.get_y() + bar.get_height() / 2, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=7.4, fontweight="bold")
    ax.axvline(0, color="#334155", linewidth=1.0); ax.invert_yaxis()
    ax.set_xlim(-lim, lim); ax.set_xlabel("IRLS Log-Odds Contribution")
    ax.set_title(f"D. Real Case {cs['lead_id']} (Age {cs['age_band']}, P={cs['champ_prob']*100:.1f}%)")
    ax.grid(axis="x")

    plt.tight_layout(rect=[0, 0.01, 1, 0.945])
    c3 = "bank_equity_and_explain.png"
    fig.savefig(assets_dir / c3, dpi=160); plt.close(fig)
    return [c1, c2, c3]
