# `bank-marketing-regime-conformal-platform`

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python: 3.11 | 3.12](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB.svg)
![Data: 100% Real UCI #222 (0 Synthetic)](https://img.shields.io/badge/Data-100%25%20Real%20UCI%20%23222-0F766E.svg)
![License Dataset: CC BY 4.0](https://img.shields.io/badge/Dataset%20License-CC%20BY%204.0-1E3A8A.svg)

**Plataforma real de gobernanza analítica y cambio de régimen macroeconómico** sobre **UCI ML Repository #222 — Bank Marketing** (`bank-additional-full.csv`, Moro et al. 2014, **CC BY 4.0**, **`41,188` campañas reales de banca portuguesa `2008–2010`, `0` filas sintéticas**).

> **Aviso de transparencia:** Todos los registros son **100 % reales** (`0` sintéticos). Las tarifas de call-center (`€38` llamada / `€180` LTV depósito / `€6` revisión HITL) son **ilustrativas para docencia**. Se reportan íntegramente tanto las ganancias como los fallos provocados por el cambio brusco de tasa base (`4.84 % → 19.47 % → 52.14 %`).

- **Demo interactiva offline (GitHub Pages):** https://alexmontejodeluna.github.io/bank-marketing-regime-conformal-platform/
- **Autor:** Alejandro Montejo de Luna

---

## El hallazgo central: doble espejismo real (`duration` + proxies macroeconómicas)

| Escenario / Modelo | ROC-AUC | PR-AUC | Brier | ECE | Lectura honesta |
|---|---:|---:|---:|---:|---|
| **`random_split_leaked_duration_gbt`** (`25` vars, split aleatorio) | `0.9445` | `0.5793` | `0.0513` | `0.0158` | Espejismo clásico tipo Kaggle (mezcla años y filtra `duration` post-llamada). |
| **`random_split_with_macro_gbt`** (`24` vars, sin `duration`) | `0.7564` | `0.3483` | `0.0697` | `0.0081` | Sigue mezclado temporalmente (`2008` y `2009`). |
| **`chrono_leaked_duration_gbt`** (`2008→2009`) | `0.7973` | `0.4398` | `0.1648` | `0.1512` | Se entrena con `duration` pero ya cae en el holdout real de `2009`. |
| **`chrono_leaked_deployed_zero`** (`duration=0` al llamar) | `0.6043` | `0.2818` | `0.1969` | `0.1959` | **Colapso `−0.1930` ROC** al usar el modelo *antes* de llamar. |
| **`chrono_with_macro_irls`** (`24` vars con macro) | `0.4685` | `0.2176` | `0.1894` | `0.1724` | **Colapso por proxies de año:** `euribor3m`/`nr_employed` no se solapan entre `2008` y `2009`. |
| **`chrono_with_macro_gbt`** (`24` vars con macro) | `0.5704` | `0.2679` | `0.1806` | `0.1510` | Los árboles quedan congelados en una hoja constante en `2009`. |
| **`prev_contact_heuristic`** (regla CRM simple) | `0.5953` | `0.2824` | `0.1551` | `0.0876` | Supera a ambos modelos envenenados por variables macro. |
| **`clean_crm_gbt_platt`** (`19` vars CRM, sin macro) | `0.7286` | `0.3681` | `0.1795` | `0.1426` | Recupera señal generalizable al eliminar series macro no estacionarias. |
| **`clean_crm_irls_platt`** (**campeón por parsimonia y PR**) | **`0.7263`** | **`0.3989`** | **`0.1757`** | **`0.1288`** | **`+0.2578` ROC frente a `chrono_with_macro_irls`** (`PAVA`: `ECE 0.0656`). |

### Otros resultados verificables (`results/metrics.json`)
- **Almacén SQLite Medallion (`8/8` aserciones `PASS`):** `41,188` filas crudas → `12` duplicados exactos en cuarentena → `41,176` Silver limpias; `39,661` centinelas `pdays=999` reparados; `4` llamadas `duration=0`; `12,716` celdas `"unknown"` contabilizadas; años reconstruidos **`2008` (`4.84 %`, Euríbor `3.053–5.045`), `2009` (`19.47 %`, `0.700–1.811`), `2010` (`52.14 %`, `0.634–1.050`)**.
- **Conformal `90 %` (`α=0.10`, `clean_crm_irls_platt`):** Marginal `y=0 100.0 %` / `y=1 73.70 %` (`46.40 %` HITL) → **Mondrian `y=0 88.44 %` / `y=1 93.65 %`** (`65.39 %` HITL, `0.00 %` conjuntos vacíos).
- **Deriva macro real `2009 → 2010` (`19.93 % → 49.69 %` tasa base):** `IRLS` (`0.6171` ROC) resiste mucho mejor que `GBT` (`0.5259` ROC); **Platt local baja `ECE 0.4305 → 0.2921` (`−32.1 %`)** y `Brier 0.4304 → 0.3261`.
- **ROI ilustrativo de call-center (`€38` llamada / `€180` LTV, `p*=0.2111`):** `call_all` **`−€16,692`** (`−5.6 %`) · `random_20pct` **`−€5,072`** (`−8.5 %`) · `clean_irls_bayes` / `clean_gbt_bayes` **`€0`** *(nota honesta: la tasa base de entrenamiento `4.75 %` comprime las probabilidades Platt alrededor de `0.0705`, por debajo de `p*=0.2111`, evitando llamadas a pérdida)* · `mondrian_hitl` **`+€1,902.30`** (`+1.7 %`) · `prev_contact_rule` **`+€41,370`** (`+168.8 %`).
- **Equidad por edad y canal (`Equal-FPR`):**
  - Canal (`cellular` vs `telephone`): **`ΔFPR = 2.12 pp` (`PASS`)**.
  - Edad (`<30`, `30-44`, `45-59`, `60+`): **`ΔFPR = 74.05 pp` (`FAIL` honesto)** porque el segmento `60+` salta al **`37.77 %`** de suscripción en finales de `2009` (`77.32 %` FPR frente a `3.27 %–10.95 %` en los demás tramos).
- **Ledger SHA-256 SQLite:** **`67` filas válidas** (`ead2d5aaacfabbf7...`).

---

## Evidencia visual

### 1. Doble espejismo (`duration` + macro), cambio de régimen `2008→2010` y ROI ilustrativo
![Doble espejismo UCI #222 y ROI](assets/bank_leakage_and_roi.png)

### 2. Fiabilidad, backtest cronológico, Mondrian `90 %` y recalibración `2010`
![Conformal Mondrian y deriva 2010](assets/bank_conformal_and_2010_shift.png)

### 3. Equidad por edad/canal y explicabilidad global/local (`BANK-31299`)
![Equidad por edad/canal y explicabilidad](assets/bank_equity_and_explain.png)

---

## Documentación y demo interactiva

- **Studio interactivo offline (7 pestañas):** [docs/index.html](docs/index.html)
- [Arquitectura Medallion y exclusión de `duration`/macro](docs/arquitectura_bank_regime.md)
- [Guía docente de 16 h](docs/guia_docente_16h.md)
- [Rúbrica de evaluación](docs/rubrica_marketing_ia.md)
- [Dossier de gobernanza autogenerado](results/bank_marketing_governance_dossier.md)

## Inicio rápido

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"

bank-ops run          # descarga UCI #222 una sola vez en data/raw/
bank-ops verify-saved
python -m pytest -v --basetemp=.tmp_pytest   # 100% offline con slice real (180 filas)
bank-ops score examples/sample_lead.json

uvicorn bank_regime_ai.api.app:app --reload --port 8000
```

### Subcomandos CLI (`bank-ops`, 8)
`run` · `verify-saved` · `summary` · `leakage` · `shift-2010` · `equity` · `economics` · `score <json_path>`

### Endpoints FastAPI (`15`)
`GET /health` · `/dataset/summary` · `/dataset/assertions` · `/leakage/summary` · `/models/benchmark` · `/models/backtest` · `/models/shift-2010` · `/conformal/summary` · `/economics/roi` · `/equity/age-band` · `/equity/channel` · `/explain/global` · `/explain/case` · `/ledger/verify` · `POST /predict/lead`

---

## Licencia y atribución

- Código: licencia **MIT** — © 2026 **Alejandro Montejo de Luna**.
- Dataset: **Moro, S., Cortez, P., & Rita, P. (2014).** *A Data-Driven Approach to Predict the Success of Bank Telemarketing.* Decision Support Systems, UCI ML Repository #222 (**CC BY 4.0**).
