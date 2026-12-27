# Arquitectura Medallion y Prevención de Fuga — UCI #222 Bank Marketing

`bank-marketing-regime-conformal-platform` procesa **41,188 campañas reales** de banca minorista portuguesa (**UCI ML Repository #222**, Moro et al. 2014, **CC BY 4.0**, **`0` filas sintéticas**) a través de tres capas SQLite auditables:

1. **Bronze Quarantine (`bronze_quarantine`):** Aísla los `12` duplicados exactos antes del modelado (`41,188 → 41,176` registros).
2. **Silver Normalized (`silver_campaigns`):** Reconstruye el año cronológico real (`2008`, `2009`, `2010`) mediante los ciclos mensuales, separa el centinela `pdays=999` (`39,673` filas) en `is_prev_contacted` + `pdays_clean`, marca `duration=0` (`4` filas), contabiliza celdas `"unknown"` y deriva los cuatro tramos de edad (`<30`, `30-44`, `45-59`, `60+`).
3. **Gold Features (`gold_features`):** Divide `2008–2009` de forma estrictamente cronológica (`65% train / 15% cal / 20% test`) y reserva **`2010` completo** (`n=2,058`, tasa de suscripción **`52.14 %`**) como escenario real de cambio de régimen macroeconómico (`shift_cal / shift_test`).

## Por qué excluir `duration` es obligatorio
`duration` (segundos que duró la llamada) solo se conoce **después** de hablar con el cliente. Entrenar con ella produce un espejismo de validación excelente que colapsa en cuanto el modelo se despliega **antes** de realizar la llamada. Este repositorio mantiene un experimento explícito (`leaked_duration_mirage_gbt` vs `leaked_deployed_at_call_time`) separado de la matriz limpia de `18` variables pre-llamada.

*Autor: Alejandro Montejo de Luna — Solo fines educativos y de ingeniería de IA reproducible.*
