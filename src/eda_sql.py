"""
Enfoque  : EDA hipótesis-driven (cada query contrasta una hipótesis del README, no es exploración aleatoria)
"""

import duckdb as dk
from pathlib import Path
OUT_DIR = Path("data/processed")

# Conexión en memoria: el motor vive solo durante el script
con = dk.connect()

# Vista sobre el parquet: cero copias de datos, lectura columnar directa.
# Este es el patrón lakehouse: el parquet ES la base de datos.

con.execute("""
    CREATE VIEW telco AS
    SELECT * FROM read_parquet('data/processed/telco_processed.parquet')
""")

# Q1: H1 CONTRACTUAL — churn por tipo de contrato

q_contract = """
SELECT
    Contract,
    COUNT(*)                          AS customers,
    SUM(churn_bin)                    AS churned,
    ROUND(AVG(churn_bin) * 100, 2)    AS churn_rate_pct,
    ROUND(AVG(MonthlyCharges), 2)     AS avg_monthly_charge
FROM telco
GROUP BY Contract
ORDER BY churn_rate_pct DESC
"""

# Q2: H4 SATURACIÓN — deciles de cargo vía NTILE 
# NTILE(10) particiona la muestra en 10 baldes ordenados por cargo:
# decil 1 = los más baratos, decil 10 = los más caros.

q_deciles = """
WITH deciles AS (
    SELECT
        churn_bin,
        MonthlyCharges,
        NTILE(10) OVER (ORDER BY MonthlyCharges) AS decile
    FROM telco
)
SELECT
    decile,
    ROUND(MIN(MonthlyCharges), 2)     AS min_charge,
    ROUND(MAX(MonthlyCharges), 2)     AS max_charge,
    COUNT(*)                          AS customers,
    ROUND(AVG(churn_bin) * 100, 2)    AS churn_rate_pct
FROM deciles
GROUP BY decile
ORDER BY decile
"""

#  Q3: COHORTES DE TENURE + ACUMULADO CON VENTANA
# Ventana sobre agregado: SUM(SUM(x)) OVER (...) = acumulado del churn

q_tenure = """
WITH bands AS (
    SELECT
        CASE
            WHEN tenure BETWEEN 0  AND 12 THEN '01: 0-12m'
            WHEN tenure BETWEEN 13 AND 24 THEN '02: 13-24m'
            WHEN tenure BETWEEN 25 AND 48 THEN '03: 25-48m'
            ELSE                               '04: 49-72m'
        END AS tenure_band,
        churn_bin
    FROM telco
)
SELECT
    tenure_band,
    COUNT(*)                       AS customers,
    ROUND(AVG(churn_bin)*100, 2)   AS churn_rate_pct,
    SUM(SUM(churn_bin)) OVER (ORDER BY tenure_band)          AS cum_churned,
    ROUND(100.0 * SUM(SUM(churn_bin)) OVER (ORDER BY tenure_band)
                / SUM(SUM(churn_bin)) OVER (), 2)            AS cum_share_pct
FROM bands
GROUP BY tenure_band
ORDER BY tenure_band
"""

# Q4: TECNOLOGÍA — churn por InternetService

q_tech = """
SELECT
    InternetService,
    COUNT(*)                     AS customers,
    ROUND(AVG(churn_bin)*100, 2) AS churn_rate_pct,
    ROUND(AVG(tenure), 1)        AS avg_tenure
FROM telco
GROUP BY InternetService
ORDER BY churn_rate_pct DESC
"""

#  Q5: PERCENT_RANK — top 20% gastadores vs resto

q_spend = """
WITH ranked AS (
    SELECT
        churn_bin,
        PERCENT_RANK() OVER (ORDER BY MonthlyCharges) AS pr_charge
    FROM telco
)
SELECT
    CASE WHEN pr_charge >= 0.8
         THEN 'Top 20% gasto' ELSE 'Resto 80%' END AS segment,
    COUNT(*)                     AS customers,
    ROUND(AVG(churn_bin)*100, 2) AS churn_rate_pct
FROM ranked
GROUP BY 1
ORDER BY 1
"""

def main() -> None:
    for nombre, q in [("Q1_CONTRATO", q_contract), ("Q2_DECILES", q_deciles),
                      ("Q3_TENURE", q_tenure),     ("Q4_TECH", q_tech),
                      ("Q5_GASTO", q_spend)]:
        print(f"{nombre}")
        con.sql(q).show()

    # Capa semántica: los deciles se persisten para la Fase 5
    
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    con.execute(f"""
        COPY ({q_deciles})
        TO '{OUT_DIR.as_posix()}/agg_deciles.parquet' (FORMAT PARQUET)
    """)
    print(f"\n[EXPORT] {OUT_DIR / 'agg_deciles.parquet'}")

if __name__ == "__main__":
    main()