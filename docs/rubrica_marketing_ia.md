# Rúbrica de Evaluación — Marketing Bancario Responsable e IA Aplicada

| Criterio | Peso | Insuficiente (0–4) | Adecuado (5–7) | Excelente (8–10) |
|---|---:|---|---|---|
| **Higiene y fuga temporal** | 25 % | Deja `duration` o usa split aleatorio. | Detecta `duration` y duplicados. | Cuantifica el colapso `mirage → call-time` y repara `pdays=999` con aserciones SQL. |
| **Calibración y deriva 2010** | 20 % | Reporta solo ROC-AUC global. | Evalúa Platt/PAVA en `2009`. | Explica por qué cambia la tasa base `2008→2010` y aplica recalibración local documentando límites. |
| **Conformal Mondrian (`90 %`)** | 20 % | Confunde cobertura marginal y condicional. | Compara marginal vs Mondrian. | Justifica el coste/beneficio de derivar leads ambiguos a supervisor HITL. |
| **Economía unitaria ilustrativa** | 20 % | Usa umbral `0.50` sin análisis de coste. | Compara políticas básicas de llamada. | Deduce `p* = c / LTV`, evalúa el barrido de umbrales y declara que las tarifas son ilustrativas. |
| **Equidad y explicabilidad** | 15 % | No audita edad ni canal. | Calcula `ΔFPR` antes/después. | Aplica `Equal-FPR`, revisa retención de TPR e interpreta los *log-odds* de un suscriptor real. |

*Autor: Alejandro Montejo de Luna — Evaluación formativa.*
