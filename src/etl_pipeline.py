#ETL: INGESTA, AUDITORÍA DE CALIDAD Y TRANSFORMACIÓN BASE

import sys
from pathlib import Path
import polars as pl

# RUTAS (el GPS)

RAW_PATH = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
OUT_DIR = Path("data/processed")

# ESQUEMA (schema-on-read) TotalCharges se lee a PROPÓSITO como texto: viene sucio (celdas vacías o con espacios) y lo sanearemos en dos pasos controlados.

SCHEMA: dict[str, pl.DataType] = {
    "customerID": pl.Utf8,        # clave primaria (cédula del cliente)
    "gender": pl.Categorical,
    "SeniorCitizen": pl.Int8,     # 0/1 cabe en 1 byte
    "Partner": pl.Categorical,
    "Dependents": pl.Categorical,
    "tenure": pl.Int16,           # meses de antigüedad (0–72)
    "PhoneService": pl.Categorical,
    "MultipleLines": pl.Categorical,
    "InternetService": pl.Categorical,
    "OnlineSecurity": pl.Categorical,
    "OnlineBackup": pl.Categorical,
    "DeviceProtection": pl.Categorical,
    "TechSupport": pl.Categorical,
    "StreamingTV": pl.Categorical,
    "StreamingMovies": pl.Categorical,
    "Contract": pl.Categorical,
    "PaperlessBilling": pl.Categorical,
    "PaymentMethod": pl.Categorical,
    "MonthlyCharges": pl.Float64,
    "TotalCharges": pl.Utf8,      # <- texto a propósito (ver sanitize)
    "Churn": pl.Categorical,      # variable objetivo (target)
}

# Columnas Yes/No puras que se volverán interruptores 0/1 para el modelo

YES_NO_COLS: list[str] = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]


def load_raw(path: Path) -> pl.DataFrame:

    #Ingesta del CSV con esquema estricto. Devuelve el DataFrame crudo.
    
    return pl.read_csv(path, schema_overrides=SCHEMA)


def sanitize(df: pl.DataFrame) -> pl.DataFrame:
    
    #Sanea TotalCharges: quita espacios y convierte a flotante. strict=False => celdas no numéricas se vuelven null, no explotan
    
    return df.with_columns(
        pl.col("TotalCharges").str.strip_chars().cast(pl.Float64, strict=False)
    )


def audit_quality(df: pl.DataFrame) -> None:
    
    #Reporte de calidad + gates de validación. No devuelve nada
    
    print(f"[SHAPE] Filas={df.height} | Columnas={df.width}")

    nulos = df.null_count().row(0)
    rep = pl.DataFrame({"columna": df.columns, "nulos": list(nulos)})
    print("[NULOS]\n", rep.filter(pl.col("nulos") > 0))

    n_dup = df.filter(pl.col("customerID").is_duplicated()).height
    print(f"[PK] customerID duplicados: {n_dup}")

    print("[TARGET]\n", df.group_by("Churn").len().sort("Churn"))
    tasa = df.filter(pl.col("Churn") == "Yes").height / df.height
    print(f"[CHURN RATE] {tasa:.2%}")

    #  GATES: si algo falla, el pipeline se detiene AQUÍ 
    
    assert df.height == 7043 and df.width == 21, "Shape inesperado"
    assert n_dup == 0, "Clave primaria corrupta"
    assert df.filter(pl.col("tenure").is_between(0, 72)).height == df.height
    assert df.filter(pl.col("MonthlyCharges") <= 0).height == 0

    tc = df.filter(pl.col("TotalCharges").is_null())
    print(f"[TotalCharges] nulos={tc.height} | con tenure==0: "
          f"{tc.filter(pl.col('tenure') == 0).height}")
    assert tc.filter(pl.col("tenure") == 0).height == tc.height


def transform_base(df: pl.DataFrame) -> pl.DataFrame:
    
    # Transformaciones defendibles de la Fase 1. Devuelve el DF limpio.
    # Imputación con LÓGICA DE DOMINIO: tenure==0 => primera factura
    
    df = df.with_columns(
        pl.when(pl.col("TotalCharges").is_null())
        .then(pl.col("MonthlyCharges"))
        .otherwise(pl.col("TotalCharges"))
        .alias("TotalCharges")
    )
    # Flags 0/1 para el modelo; las categóricas originales quedan para BI
    
    df = df.with_columns(
        [(pl.col(c) == "Yes").cast(pl.Int8).alias(f"{c}_bin") for c in YES_NO_COLS]
        + [(pl.col("Churn") == "Yes").cast(pl.Int8).alias("churn_bin")]
    )
    return df

def main() -> None:
    print(sys.version)
    df = sanitize(load_raw(RAW_PATH))
    audit_quality(df)
    df = transform_base(df)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "telco_processed.parquet"
    df.write_parquet(out)
    print(f"[EXPORT] {out} | shape final={df.shape}")


if __name__ == "__main__":
    main()