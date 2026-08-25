# Telco Churn Intelligence End-to-End Statistical Modeling, Survival Analysis & Business Intelligence for Customer Retention

Data Engineering (Polars · SQL/CTEs/Window Functions) · Statistical Inference (Logit · Kaplan-Meier · Cox) · BI (Power BI · Power Query M · DAX · VertiPaq)_

---

## Abstract

En industrias de suscripción, la fuga de clientes (churn) erosiona el ingreso recurrente mensual (MRR) y el valor de vida del cliente (CLV). Este proyecto desarrolla un sistema end-to-end de detección y cuantificación de churn sobre el **Telco Customer Churn Dataset (N = 7,043 × 21)**, integrando: (1) un pipeline ETL reproducible con auditoría de calidad de datos; (2) regresión logística multivariable con inferencia completa (odds ratios, efectos marginales, diagnósticos); (3) análisis de supervivencia (Kaplan-Meier, log-rank, Cox) para estimar la vida esperada del cliente como puente actuarial hacia el CLV; y (4) un modelo de datos estrella en Power BI con medidas DAX para priorización de retención por impacto económico.

## 1. Problema de Negocio

La retención es la variable financiera dominante en modelos de suscripción: adquirir un cliente nuevo cuesta entre **5× y 25×** más que retener uno existente (Bain & Company, citado en Reichheld & Schefter, 2000). Sin un modelo cuantitativo, la retención opera en modo **reactivo** (ofertas al momento de la cancelación), con baja efectividad. Con probabilidades calibradas y vidas esperadas estimadas, la retención se vuelve **proactiva y priorizable**: se interviene primero al cliente con mayor probabilidad de fuga × mayor valor en riesgo.

**Pregunta rectora:** ¿Qué determinantes contractuales, tecnológicos y demográficos dominan la probabilidad y el timing del churn, y cuánto ingreso recurrente está en riesgo?

## 2. Preguntas de Investigación

1. ¿Qué determinantes (contrato, servicios, pagos, demografía) dominan la probabilidad de churn, ceteris paribus?
2. ¿Cuál es la vida esperada del cliente y cómo colapsa según tipo de contrato y servicios de soporte?
3. ¿Qué volumen de MRR está en riesgo y en qué segmentos se concentra?
4. ¿Cómo se traduce la inferencia estadística en un tablero ejecutivo accionable?

## 3. Hipótesis Estadísticas (Contrastables)

| ID | H₀ / H₁ | Prueba | Regla de decisión (α = 0.05) |

|---|---|---|---|
| H1 | H₀: OR_{Month-to-month} ≤ 1 vs H₁: OR > 1 | Wald (unilateral) sobre β del Logit multivariable | Rechazar H₀ si p < 0.05 |
| H2 | H₀: β_{tenure} = 0 vs H₁: β_{tenure} < 0 | Wald + LR-test de no linealidad (término cuadrático) | LR significativo ⇒ no linealidad |
| H3 | H₀: HR_{TechSupport} = 1 vs H₁: HR < 1 (factor protector) | Cox PH + log-rank estratificado | Rechazar H₀ si p < 0.05 |
| H4 | H₀: β_{MonthlyCharges} = 0 vs H₁: β > 0 | Wald + LR-test de interacción Contrato×Charges | Interacción significativa ⇒ moderación |
| H5 (ingeniería) | Discrepancia entre motores = 0 | Reconciliación DAX vs SQL/Python por segmento | |Δ| < 1e-9 |

## 4. Objetivos

**General:** Desarrollar y validar un sistema end-to-end de detección y cuantificación de churn que integre ingeniería de datos, inferencia estadística y business intelligence para sustentar decisiones de retención proactiva con impacto económico medible.

**Específicos:**

1. Construir un pipeline ETL reproducible con auditoría de calidad (esquema de tipos, nulos, rangos lógicos) en Polars y SQL.
2. Caracterizar patrones de churn mediante EDA con CTEs y window functions (NTILE, PERCENT_RANK, agregaciones por cohorte).
3. Especificar la regresión logística multivariable con inferencia completa (OR, efectos marginales, VIF, Hosmer-Lemeshow, AUC-ROC) y contrastar H1, H2, H4.
4. Estimar vidas esperadas por estrato con Kaplan-Meier + log-rank y modelar el hazard instantáneo con Cox (H3), derivando E[T] = ∫S(t)dt como puente actuarial al CLV.
5. Diseñar el modelo estrella e implementarlo en Power BI (Power Query M, DAX, optimización VertiPaq) con medidas de MRR en riesgo y CLV esperado.
6. Integrar la evidencia en reporte técnico bajo el Contrato Documento-Código.

## 5. Dataset y Citación

**Fuente:** BlastChar. (2017). *Telco Customer Churn* [Conjunto de datos]. Kaggle. [https://www.kaggle.com/datasets/blastchar/telco-customer-churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (origen: datos de muestra de IBM Watson Analytics).

Valores de referencia documentados (a auditar en Fase 1): N = 7,043 × 21; churn ≈ 26.5%; `TotalCharges` con nulos en tenure = 0.

## 6. Arquitectura End-to-End

```text
RAW CSV (7,043 × 21)
        ↓
ETL & DATA QUALITY (Polars + SQL)
        ↓
EDA & WINDOW FUNCTIONS (SQL: CTEs, NTILE, PERCENT_RANK)
        ↓
FEATURE ENGINEERING (Polars)
        ↓
REGRESIÓN LOGÍSTICA (Statsmodels: OR, VIF, HL, AUC-ROC)
        ↓
SUPERVIVENCIA (Lifelines: KM, log-rank, Cox, E[T]=∫S(t)dt)
        ↓
MODELO ESTRELLA (dim_* · fact_*)
        ↓
POWER BI (Power Query M · DAX · VertiPaq)
        ↓
REPORTE TÉCNICO (Quarto)
```

## 7. Contrato Documento-Código

1. Ningún método se declara en README/reporte sin script que lo implemente en `src/`.
2. Ningún script existe sin resultado reportado y trazable.
3. Todo número publicado proviene de un log de ejecución, no de transcripción manual.

## Recomendaciones Estratégicas (Prioridades de Negocio)

| # | Prioridad | Evidencia empírica | Acción de negocio |
|---|-----------|--------------------|-------------------|

| 1 | **Auditoría de fibra óptica** | `internet_fiber` OR = 4.415 (IC 2.77–7.03): el mayor factor de riesgo | Investigar calidad de servicio, precio y soporte técnico en clientes fiber |
| 2 | **Migración a contratos largos** | `contract_2y` OR = 0.229 y `contract_1y` OR = 0.471: el mayor factor protector | Incentivar con descuentos la migración de month-to-month a contratos de 1–2 años |
| 3 | **Onboarding de clientes nuevos** | 55.48% del churn ocurre en los primeros 12 meses; `tenure_z` OR = 0.455 | Programa de acompañamiento en los primeros meses críticos |

## Autor

**Zadquiel E. Nieves** — Estudiante de Estadística y Ciencias Actuariales, Universidad Central de Venezuela (UCV).
