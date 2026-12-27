"""Automated governance dossier for UCI #222 Bank Marketing platform."""

from __future__ import annotations

from typing import Any


def render_dossier(metrics: dict[str, Any]) -> str:
    ds, bm, ec, eq, led = metrics["dataset"], metrics["benchmark"], metrics["economics"], metrics["equity"], metrics["ledger"]
    sh, cf, ch = bm["regime_shift_2010"], bm["conformal"], bm["champion_model"]
    lines = [
        "# Dossier de Gobernanza Analítica — Bank Marketing (UCI #222)",
        "",
        "> **Fuente real:** UCI ML Repository #222 (`bank-additional-full.csv`, Moro et al. 2014, CC BY 4.0) — **`0` filas sintéticas**. Tarifas comerciales ilustrativas para docencia.",
        "",
        "## 1. Doble espejismo real (`duration` + proxies macroeconómicas)",
        f"- Filas crudas: **`{ds['raw_rows']}`** → duplicados en cuarentena: **`{ds['quarantined_duplicates']}`** → Silver limpio: **`{ds['silver_clean_rows']}`**",
        f"- Split aleatorio + `duration` (`Kaggle mirage`): ROC **`{bm['models']['random_split_leaked_duration_gbt']['roc_auc']}`** / PR `{bm['models']['random_split_leaked_duration_gbt']['pr_auc']}`",
        f"- Split aleatorio + macro (`24` vars): ROC **`{bm['models']['random_split_with_macro_gbt']['roc_auc']}`**",
        f"- Cronológico `2008→2009` + macro: IRLS **`{bm['models']['chrono_with_macro_irls']['roc_auc']}`** / GBT **`{bm['models']['chrono_with_macro_gbt']['roc_auc']}`**",
        f"- **Campeón limpio sin macro (`{ch}`, 19 vars CRM):** ROC **`{bm['models'][ch]['roc_auc']}`** / PR **`{bm['models'][ch]['pr_auc']}`** (ganancia IRLS vs con macro: **`+{bm['leakage_gap']['macro_proxy_irls_gain_roc']}` ROC**)",
        "",
        "## 2. Conformal 90 % y cambio de régimen macro 2010",
        f"- Marginal: `y=0 {cf['marginal']['coverage_y0']*100:.2f} %` / `y=1 {cf['marginal']['coverage_y1']*100:.2f} %` (`{cf['marginal']['abstain_hitl_pct']} %` HITL)",
        f"- Mondrian: `y=0 {cf['mondrian']['coverage_y0']*100:.2f} %` / **`y=1 {cf['mondrian']['coverage_y1']*100:.2f} %`** (`{cf['mondrian']['abstain_hitl_pct']} %` HITL, `{cf['mondrian']['empty_set_pct']} %` vacíos)",
        f"- Deriva `2009 ({sh['test_2009_pos_pct']} %) → 2010 ({sh['test_2010_pos_pct']} %)`: ECE crudo `{sh['shift_2010_raw']['ece']}` → Platt local **`{sh['shift_2010_platt_local']['ece']}`** (`{sh['ece_reduction_pct']} %` reducción); `IRLS {sh['shift_2010_irls_roc']}` vs `GBT {sh['shift_2010_gbt_roc']}`",
        "",
        "## 3. Equidad por edad y canal (`Equal-FPR`)",
        f"- Edad: `ΔFPR {eq['by_age_band']['raw_delta_fpr_pp']} pp` (`{eq['by_age_band']['raw_verdict']}`) → `Equal-FPR {eq['by_age_band']['mit_delta_fpr_pp']} pp` (**`{eq['by_age_band']['mit_verdict']}`**)",
        f"- Canal: `ΔFPR {eq['by_channel']['raw_delta_fpr_pp']} pp` (`{eq['by_channel']['raw_verdict']}`) → `Equal-FPR {eq['by_channel']['mit_delta_fpr_pp']} pp` (**`{eq['by_channel']['mit_verdict']}`**)",
        "",
        "## 4. ROI ilustrativo de call-center (`€38` llamada / `€180` LTV)",
        f"- `call_all`: **`€{ec['policies']['call_all']['net_profit_eur']:,.2f}`** (`{ec['policies']['call_all']['roi_pct']} %`)",
        f"- `clean_irls_bayes`: **`€{ec['policies']['clean_irls_bayes']['net_profit_eur']:,.2f}`** (`{ec['policies']['clean_irls_bayes']['roi_pct']} %`)",
        f"- `mondrian_hitl`: **`€{ec['policies']['mondrian_hitl']['net_profit_eur']:,.2f}`** (`{ec['policies']['mondrian_hitl']['roi_pct']} %`)",
        "",
        f"## 5. Ledger SHA-256: `{led['rows']}` filas válidas (`{led['head_hash'][:16]}...`) — Alejandro Montejo de Luna",
    ]
    return "\n".join(lines) + "\n"
