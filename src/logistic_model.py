"""
- Continuas estandarizadas (Z-score) => OR interpretable por 1 desviación estándar.
- Categóricas dummy con categoría de referencia explícita.
- LRT ómnibus: modelo completo vs modelo nulo (solo intercepto).
- VIF: multicolinealidad entre regresores.
"""

import pickle
from pathlib import Path
import numpy as np
import polars as pl
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

DATA_PATH = Path("data/processed/telco_processed.parquet")
MODEL_DIR = Path("models")

def build_design(df: pl.DataFrame) -> pl.DataFrame:
    
    """Construye la matriz de diseño del modelo M1"""
    return df.with_columns(
        
        # Z-score de continuas (OR comparables por 1 SD)
        ((pl.col("tenure") - pl.col("tenure").mean())
         / pl.col("tenure").std()).alias("tenure_z"),
        ((pl.col("MonthlyCharges") - pl.col("MonthlyCharges").mean())
         / pl.col("MonthlyCharges").std()).alias("charges_z"),
        
        # Dummies de Contrato (referencia: Month-to-month) -> H1
        (pl.col("Contract") == "One year").cast(pl.Int8).alias("contract_1y"),
        (pl.col("Contract") == "Two year").cast(pl.Int8).alias("contract_2y"),
        
        # Dummies de Internet (referencia: sin internet) -> control tecnológico
        (pl.col("InternetService") == "DSL").cast(pl.Int8).alias("internet_dsl"),
        (pl.col("InternetService") == "Fiber optic").cast(pl.Int8).alias("internet_fiber"),
        
        # Servicios protectores -> H3
        (pl.col("OnlineSecurity") == "Yes").cast(pl.Int8).alias("security_yes"),
        (pl.col("TechSupport") == "Yes").cast(pl.Int8).alias("support_yes"),
    )

# Regresores de M1 (el intercepto lo añade statsmodels)
REGRESSORS = [
    "tenure_z", "charges_z",
    "contract_1y", "contract_2y",
    "internet_dsl", "internet_fiber",
    "security_yes", "support_yes",
    "SeniorCitizen",
]

def fit_logit(df: pl.DataFrame):
    """Estima el Logit por máxima verosimilitud y devuelve el resultado."""
    X = sm.add_constant(df.select(REGRESSORS).to_pandas().astype(float))
    y = df["churn_bin"].to_pandas().astype(int)
    return sm.Logit(y, X).fit(disp=0)


def vif_table(df: pl.DataFrame) -> pl.DataFrame:
    """VIF por regresor (regla: VIF > 5 => multicolinealidad preocupante)."""
    X = sm.add_constant(df.select(REGRESSORS).to_pandas().astype(float))
    rows = [
        {"variable": name,
         "VIF": round(variance_inflation_factor(X.values, i + 1), 3)}
        for i, name in enumerate(REGRESSORS)
    ]
    return pl.DataFrame(rows)

def odds_ratio_table(res) -> pl.DataFrame:
    
    """β, Odds Ratio = exp(β), IC 95% del OR y p-valor."""
    ci = res.conf_int()
    rows = [
        {
            "variable": name,
            "beta": round(res.params[name], 4),
            "OR": round(np.exp(res.params[name]), 4),
            "OR_ci_low": round(np.exp(ci.loc[name, 0]), 4),
            "OR_ci_high": round(np.exp(ci.loc[name, 1]), 4),
            "p_value": f"{res.pvalues[name]:.4e}",
        }
        for name in res.params.index if name != "const"
    ]
    return pl.DataFrame(rows)

def main() -> None:
    df = build_design(pl.read_parquet(DATA_PATH))
    res = fit_logit(df)

    print("FASE 3 — LOGIT M1 (EFECTOS PRINCIPALES)")
    print(f"N = {int(res.nobs)} | Eventos churn = {int(res.model.endog.sum())}")
    print(f"LogLik modelo = {res.llf:.2f} | LogLik nulo = {res.llnull:.2f}")
    print(f"LRT ómnibus = {res.llr:.2f} | p = {res.llr_pvalue:.3e}")
    print(f"Pseudo-R² McFadden = {res.prsquared:.4f}")

    print("MULTICOLINEALIDAD (VIF)")
    print(vif_table(df))

    print("COEFICIENTES, ODDS RATIOS E IC 95% ")
    print(odds_ratio_table(res))

    # Artefacto reutilizable para scoring en Fase 5 (Power BI)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    out = MODEL_DIR / "logit_churn_fase3.pkl"
    with open(out, "wb") as f:
        pickle.dump(res, f)
    print(f"\n[EXPORT] {out}")
    
if __name__ == "__main__":
    main()