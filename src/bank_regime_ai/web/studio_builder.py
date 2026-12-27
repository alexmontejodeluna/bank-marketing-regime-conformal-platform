"""Generate 7-tab offline interactive Bank Marketing Studio HTML (docs/index.html)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build_studio_html(metrics: dict[str, Any], serving: dict[str, Any], docs_dir: Path) -> Path:
    docs_dir.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"m": metrics, "s": serving}, ensure_ascii=False)
    html = f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bank Marketing Regime &amp; Conformal Studio — Alejandro Montejo de Luna</title>
<style>
  :root {{ --bg:#0b1220; --card:#111c33; --border:#243456; --txt:#e2e8f0; --muted:#94a3b8; --blue:#38bdf8; --teal:#2dd4bf; --amber:#fbbf24; --red:#f87171; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:Inter,system-ui,sans-serif; background:var(--bg); color:var(--txt); line-height:1.5; }}
  header {{ padding:22px 28px; border-bottom:1px solid var(--border); background:linear-gradient(120deg,#0f172a,#1e293b); }}
  header h1 {{ margin:0 0 4px; font-size:22px; }}
  header p {{ margin:0; color:var(--muted); font-size:13px; }}
  nav {{ display:flex; flex-wrap:wrap; gap:8px; padding:12px 28px; border-bottom:1px solid var(--border); background:#0f172a; }}
  nav button {{ background:#162440; color:var(--txt); border:1px solid var(--border); padding:8px 14px; border-radius:8px; cursor:pointer; font-weight:600; font-size:13px; }}
  nav button.active {{ background:#0284c7; border-color:#38bdf8; color:#fff; }}
  main {{ max-width:1180px; margin:20px auto; padding:0 20px 40px; }}
  .panel {{ display:none; }} .panel.active {{ display:block; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:14px; margin-bottom:18px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }}
  .kpi {{ font-size:26px; font-weight:800; color:var(--teal); margin-top:4px; }}
  .label {{ color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.04em; }}
  table {{ width:100%; border-collapse:collapse; margin-top:8px; font-size:13px; }}
  th,td {{ text-align:left; padding:8px 10px; border-bottom:1px solid var(--border); }}
  th {{ color:var(--blue); font-size:12px; text-transform:uppercase; }}
  .pill {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; }}
  .pass {{ background:#064e3b; color:#6ee7b7; }} .fail {{ background:#7f1d1d; color:#fca5a5; }}
  input[type=range] {{ width:100%; }}
  footer {{ text-align:center; color:var(--muted); font-size:12px; padding:18px; border-top:1px solid var(--border); }}
</style>
</head>
<body>
<header>
  <h1>bank-marketing-regime-conformal-platform <span style="font-size:13px;color:var(--teal)">v1.0.0</span></h1>
  <p>UCI #222 Bank Marketing (41,188 campañas reales, <strong>0 sintéticas</strong>) · Doble espejismo (<code>duration</code> + macro) · Shift 2010 · Mondrian 90 % — <strong>Alejandro Montejo de Luna</strong></p>
</header>
<nav id="tabs">
  <button class="active" data-t="overview">1. Resumen</button>
  <button data-t="leakage">2. Fuga duration</button>
  <button data-t="shift">3. Conformal &amp; 2010</button>
  <button data-t="roi">4. ROI Call-Center</button>
  <button data-t="equity">5. Equidad Edad/Canal</button>
  <button data-t="explain">6. Explicabilidad</button>
  <button data-t="scorer">7. Simulador Lead</button>
</nav>
<main>
  <section id="overview" class="panel active"></section>
  <section id="leakage" class="panel"></section>
  <section id="shift" class="panel"></section>
  <section id="roi" class="panel"></section>
  <section id="equity" class="panel"></section>
  <section id="explain" class="panel"></section>
  <section id="scorer" class="panel"></section>
</main>
<footer>© 2026 Alejandro Montejo de Luna · Datos reales UCI #222 (CC BY 4.0, 0 filas sintéticas) · Tarifas comerciales ilustrativas para docencia</footer>
<script>
const D = {payload};
const m = D.m, s = D.s;
const ds = m.dataset, bm = m.benchmark, ec = m.economics, eq = m.equity, ex = m.explainability;

document.querySelectorAll('#tabs button').forEach(b => b.onclick = () => {{
  document.querySelectorAll('#tabs button,.panel').forEach(e => e.classList.remove('active'));
  b.classList.add('active'); document.getElementById(b.dataset.t).classList.add('active');
}});

const champ = bm.models[bm.champion_model];
document.getElementById('overview').innerHTML = `
  <div class="grid">
    <div class="card"><div class="label">Filas reales (0 sintéticas)</div><div class="kpi">${{ds.raw_rows.toLocaleString()}}</div><div style="color:var(--muted);font-size:12px">${{ds.quarantined_duplicates}} duplicados en cuarentena · ${{ds.pdays_999_sentinel_rows.toLocaleString()}} pdays=999</div></div>
    <div class="card"><div class="label">Campeón limpio (${{bm.champion_model.replace('clean_precall_','')}})</div><div class="kpi">${{champ.roc_auc.toFixed(4)}} ROC</div><div style="color:var(--muted);font-size:12px">PR ${{champ.pr_auc.toFixed(4)}} · ECE ${{champ.ece.toFixed(4)}}</div></div>
    <div class="card"><div class="label">Ganancia quitar macro (IRLS)</div><div class="kpi" style="color:var(--teal)">+${{bm.leakage_gap.macro_proxy_irls_gain_roc}} ROC</div><div style="color:var(--muted);font-size:12px">vs Random+dur mirage −${{bm.leakage_gap.random_dur_vs_clean_roc}}</div></div>
    <div class="card"><div class="label">Ledger SHA-256</div><div class="kpi">${{m.ledger.rows}} filas</div><div style="color:var(--muted);font-size:12px">${{m.ledger.valid?'OK':'ERROR'}} · ${{m.ledger.head_hash.slice(0,12)}}…</div></div>
  </div>
  <div class="card"><h3>Aserciones SQL del almacén Medallion (8/8)</h3><table><tr><th>Aserción</th><th>Valor</th><th>Estado</th></tr>${{m.sql_assertions.map(a=>`<tr><td>${{a.name}}</td><td>${{a.value}}</td><td><span class="pill ${{a.passed?'pass':'fail'}}">${{a.passed?'PASS':'FAIL'}}</span></td></tr>`).join('')}}</table></div>`;

document.getElementById('leakage').innerHTML = `
  <div class="card"><h3>Escalera de fuga temporal (duration post-llamada vs pre-llamada limpio)</h3>
    <table><tr><th>Modelo</th><th>ROC-AUC</th><th>PR-AUC</th><th>Brier</th><th>ECE</th></tr>
      ${{Object.entries(bm.models).map(([k,v])=>`<tr><td><code>${{k}}</code></td><td>${{v.roc_auc}}</td><td>${{v.pr_auc}}</td><td>${{v.brier}}</td><td>${{v.ece}}</td></tr>`).join('')}}
    </table></div>`;

const cm = bm.conformal.marginal, cd = bm.conformal.mondrian, sh = bm.regime_shift_2010;
document.getElementById('shift').innerHTML = `
  <div class="card"><h3>Conformal Split (90 %, α=0.10) y cambio de régimen macro 2010</h3>
    <table><tr><th>Método</th><th>Cobertura y=0</th><th>Cobertura y=1</th><th>HITL (%)</th><th>Vacíos</th></tr>
      <tr><td>Marginal</td><td>${{(cm.coverage_y0*100).toFixed(2)}}%</td><td>${{(cm.coverage_y1*100).toFixed(2)}}%</td><td>${{cm.abstain_hitl_pct}}%</td><td>${{cm.empty_set_pct}}%</td></tr>
      <tr><td><strong>Mondrian</strong></td><td>${{(cd.coverage_y0*100).toFixed(2)}}%</td><td><strong>${{(cd.coverage_y1*100).toFixed(2)}}%</strong></td><td>${{cd.abstain_hitl_pct}}%</td><td>${{cd.empty_set_pct}}%</td></tr>
    </table>
    <p style="margin-top:14px">Cambio macro <strong>2008–2009 (${{sh.test_2009_pos_pct}}%) → 2010 (${{sh.test_2010_pos_pct}}%)</strong>: ECE crudo <code>${{sh.shift_2010_raw.ece}}</code> → Platt local <code>${{sh.shift_2010_platt_local.ece}}</code> (<strong>${{sh.ece_reduction_pct}}%</strong> reducción).</p>
  </div>`;

document.getElementById('roi').innerHTML = `
  <div class="card"><h3>ROI ilustrativo de call-center (holdout 2009)</h3>
    <p style="color:var(--muted);font-size:12px">${{ec.disclaimer}}</p>
    <table><tr><th>Política</th><th>Llamadas</th><th>Conversiones</th><th>Captura %</th><th>Beneficio neto (€)</th><th>ROI %</th></tr>
      ${{Object.values(ec.policies).map(v=>`<tr><td><code>${{v.policy}}</code></td><td>${{v.calls_placed}}</td><td>${{v.conversions}}</td><td>${{v.capture_pct}}%</td><td><strong>€${{v.net_profit_eur.toLocaleString()}}</strong></td><td>${{v.roi_pct}}%</td></tr>`).join('')}}
    </table></div>`;

const ab = eq.by_age_band, ch = eq.by_channel;
document.getElementById('equity').innerHTML = `
  <div class="grid">
    <div class="card"><h3>Edad — ΔFPR ${{ab.raw_delta_fpr_pp}} pp <span class="pill ${{ab.raw_verdict==='PASS'?'pass':'fail'}}">${{ab.raw_verdict}}</span> → ${{ab.mit_delta_fpr_pp}} pp <span class="pill ${{ab.mit_verdict==='PASS'?'pass':'fail'}}">${{ab.mit_verdict}}</span></h3>
      <table><tr><th>Tramo</th><th>n</th><th>FPR Raw</th><th>FPR Eq</th><th>TPR Eq</th></tr>${{ab.groups.map(r=>`<tr><td>${{r.group}}</td><td>${{r.test_rows}}</td><td>${{r.raw_fpr_pct}}%</td><td><strong>${{r.mit_fpr_pct}}%</strong></td><td>${{r.mit_tpr_pct}}%</td></tr>`).join('')}}</table></div>
    <div class="card"><h3>Canal — ΔFPR ${{ch.raw_delta_fpr_pp}} pp <span class="pill ${{ch.raw_verdict==='PASS'?'pass':'fail'}}">${{ch.raw_verdict}}</span> → ${{ch.mit_delta_fpr_pp}} pp <span class="pill ${{ch.mit_verdict==='PASS'?'pass':'fail'}}">${{ch.mit_verdict}}</span></h3>
      <table><tr><th>Canal</th><th>n</th><th>FPR Raw</th><th>FPR Eq</th><th>TPR Eq</th></tr>${{ch.groups.map(r=>`<tr><td>${{r.group}}</td><td>${{r.test_rows}}</td><td>${{r.raw_fpr_pct}}%</td><td><strong>${{r.mit_fpr_pct}}%</strong></td><td>${{r.mit_tpr_pct}}%</td></tr>`).join('')}}</table></div>
  </div>`;

document.getElementById('explain').innerHTML = `
  <div class="grid">
    <div class="card"><h3>Ranking global (permutación, n=${{ex.sample_size.toLocaleString()}})</h3><table><tr><th>Variable</th><th>Caída ROC</th></tr>${{ex.permutation_ranking.slice(0,10).map(r=>`<tr><td><code>${{r.feature}}</code></td><td>${{r.roc_auc_drop}}</td></tr>`).join('')}}</table></div>
    <div class="card"><h3>Caso real ${{ex.case_study.lead_id}} (edad ${{ex.case_study.age_band}})</h3><p>GBT+Platt: <strong>${{(ex.case_study.gbt_platt_prob*100).toFixed(2)}}%</strong> · IRLS: <strong>${{(ex.case_study.irls_prob*100).toFixed(2)}}%</strong></p><table><tr><th>Variable</th><th>Valor</th><th>Log-odds</th></tr>${{ex.case_study.waterfall_top10.slice(0,8).map(r=>`<tr><td><code>${{r.feature}}</code></td><td>${{r.raw_value}}</td><td style="color:${{r.log_odds>=0?'var(--red)':'var(--teal)'}}">${{r.log_odds>=0?'+':''}}${{r.log_odds}}</td></tr>`).join('')}}</table></div>
  </div>`;

document.getElementById('scorer').innerHTML = `
  <div class="card"><h3>Simulador pre-llamada offline (IRLS + Platt + Mondrian 90 %)</h3>
    <div class="grid" id="sliders"></div>
    <div class="card" style="background:#0f172a;margin-top:10px"><div class="label">Probabilidad calibrada</div><div class="kpi" id="liveOut">—</div><div id="liveAct" style="font-size:13px;color:var(--muted)"></div></div>
  </div>`;
const specs = [
  ['poutcome_success',0,1,1,0],
  ['is_prev_contacted',0,1,1,0],
  ['is_cellular',0,1,1,1],
  ['age',18,85,1,42],
  ['campaign',1,15,1,2],
  ['job_retired',0,1,1,0],
];
const sl = document.getElementById('sliders');
specs.forEach(([k,mn,mx,st,df]) => {{ sl.innerHTML += `<div><label style="font-size:12px"><code>${{k}}</code>: <span id="v_${{k}}">${{df}}</span></label><input type="range" id="r_${{k}}" min="${{mn}}" max="${{mx}}" step="${{st}}" value="${{df}}"></div>`; }});
function scoreNow() {{
  const map = Object.fromEntries(s.feature_names.map((n,i)=>[n,s.train_medians[i]]));
  specs.forEach(([k]) => {{ const v = parseFloat(document.getElementById('r_'+k).value); map[k]=v; document.getElementById('v_'+k).textContent=v; }});
  let zdot = s.irls.intercept;
  s.feature_names.forEach((n,i) => {{
    const xv = map[n];
    const sv = Math.sign(xv)*Math.log1p(Math.abs(xv));
    const zv = Math.max(-s.scaler.clip, Math.min(s.scaler.clip, (sv - s.scaler.median[i]) / s.scaler.scale[i]));
    zdot += zv * s.irls.coef[i];
  }});
  const rp = Math.max(1e-6, Math.min(1-1e-6, 1/(1+Math.exp(-Math.max(-35,Math.min(35,zdot))))));
  const pl = s.platt_irls.a * Math.log(rp/(1-rp)) + s.platt_irls.b;
  const p = 1/(1+Math.exp(-Math.max(-35,Math.min(35,pl))));
  const i0 = p <= s.conformal_mondrian.q0, i1 = (1-p) <= s.conformal_mondrian.q1;
  const act = (i0 && i1) ? 'HITL_SUPERVISOR_TRIAGE' : (p >= {0.2111} ? 'CALL_PRIORITY' : 'SKIP_LOW_EV');
  document.getElementById('liveOut').textContent = (p*100).toFixed(2) + ' %';
  document.getElementById('liveAct').textContent = 'Decisión recomendada: ' + act;
}}
specs.forEach(([k]) => document.getElementById('r_'+k).oninput = scoreNow);
scoreNow();
</script>
</body>
</html>
"""
    out = docs_dir / "index.html"
    out.write_text(html, encoding="utf-8")
    return out
