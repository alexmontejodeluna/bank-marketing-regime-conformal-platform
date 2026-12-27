# Guía Docente — 16 Horas (Fuga de Datos, Deriva Macro y Conformal en Banca)

**Dirigido a:** FP Superior en IA y Big Data, máster en Data Science / MBA y formación ejecutiva en analítica comercial.

| Bloque | Horas | Contenidos prácticos | Evidencia |
|---|---:|---|---|
| **1. ETL real e higiene SQL (UCI #222)** | 3 h | Descarga reproducible, cuarentena de duplicados, reparación del centinela `pdays=999` y reconstrucción `2008–2010`. | Verificar `8/8` aserciones SQL en `docs/index.html`. |
| **2. La trampa post-llamada (`duration`)** | 3 h | Comparar `leaked_duration_mirage_gbt` frente al mismo modelo desplegado con `duration=0` y frente a `18` señales limpias. | Analizar `bank_leakage_and_roi.png` y `bank-ops leakage`. |
| **3. Calibración y deriva macro 2010** | 4 h | Evaluar `IRLS L2` vs `GBT`, Platt/PAVA y recalibración local en el régimen de bajo Euríbor de `2010`. | Inspeccionar `bank_conformal_and_2010_shift.png`. |
| **4. Conformal Mondrian (90 %) y ROI** | 3 h | Garantía por clase y simulación de costes ilustrativos de call-center (`€8` llamada / `€180` LTV / `€3` HITL). | Defender el umbral Bayes `p*` en el simulador offline. |
| **5. Equidad por edad/canal y FastAPI** | 3 h | Auditoría `Equal-FPR` en `<30/30-44/45-59/60+` y `cellular/telephone`, explicabilidad por caso y tests. | Superar `pytest` y exponer un caso real `BANK-...`. |

*Autor: Alejandro Montejo de Luna — Datos reales UCI #222 (CC BY 4.0) y tarifas comerciales ilustrativas.*
