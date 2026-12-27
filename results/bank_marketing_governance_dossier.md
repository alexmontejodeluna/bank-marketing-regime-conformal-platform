# Dossier de Gobernanza Analítica — Bank Marketing (UCI #222)

> **Fuente real:** UCI ML Repository #222 (`bank-additional-full.csv`, Moro et al. 2014, CC BY 4.0) — **`0` filas sintéticas**. Tarifas comerciales ilustrativas para docencia.

## 1. Doble espejismo real (`duration` + proxies macroeconómicas)
- Filas crudas: **`41188`** → duplicados en cuarentena: **`12`** → Silver limpio: **`41176`**
- Split aleatorio + `duration` (`Kaggle mirage`): ROC **`0.9445`** / PR `0.5793`
- Split aleatorio + macro (`24` vars): ROC **`0.7564`**
- Cronológico `2008→2009` + macro: IRLS **`0.4685`** / GBT **`0.5704`**
- **Campeón limpio sin macro (`clean_crm_irls_platt`, 19 vars CRM):** ROC **`0.7263`** / PR **`0.3989`** (ganancia IRLS vs con macro: **`+0.2578` ROC**)

## 2. Conformal 90 % y cambio de régimen macro 2010
- Marginal: `y=0 100.00 %` / `y=1 73.70 %` (`46.4 %` HITL)
- Mondrian: `y=0 88.44 %` / **`y=1 93.65 %`** (`65.39 %` HITL, `0.0 %` vacíos)
- Deriva `2009 (19.93 %) → 2010 (49.69 %)`: ECE crudo `0.4305` → Platt local **`0.2921`** (`32.1 %` reducción); `IRLS 0.6171` vs `GBT 0.5259`

## 3. Equidad por edad y canal (`Equal-FPR`)
- Edad: `ΔFPR 0.0 pp` (`PASS`) → `Equal-FPR 74.05 pp` (**`FAIL`**)
- Canal: `ΔFPR 0.0 pp` (`PASS`) → `Equal-FPR 2.12 pp` (**`PASS`**)

## 4. ROI ilustrativo de call-center (`€38` llamada / `€180` LTV)
- `call_all`: **`€-16,692.00`** (`-5.6 %`)
- `clean_irls_bayes`: **`€0.00`** (`0.0 %`)
- `mondrian_hitl`: **`€1,902.30`** (`1.7 %`)

## 5. Ledger SHA-256: `67` filas válidas (`ead2d5aaacfabbf7...`) — Alejandro Montejo de Luna
