"""
(tenure_z, charges_z, dummies) desde el parquet crudo. Ninguna columna
se asume pre-existente. Guard fail-fast al inicio.
Anti-leakage: momentos (media/SD) y dummies se calculan con el TRAIN
y se APLICAN al test.
"""

from pathlib import Path
import numpy as np
import polars as pl
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/processed/telco_processed.parquet")

# Guard de esquema: columnas CRUDAS que este script exige
REQUIRED_RAW = ["tenure", "MonthlyCharges", "Contract", "InternetService",
                "OnlineSecurity", "TechSupport", "SeniorCitizen", "churn_bin"]

# Regresores del modelo M1
REGRESSORS = ["tenure_z", "charges_z",
              "contract_1y", "contract_2y",
              "internet_dsl", "internet_fiber",
              "security_yes", "support_yes",
              "SeniorCitizen"]

CONTINUAS = {"tenure": "tenure_z", "MonthlyCharges": "charges_z"}

def load_and_guard(path: Path):
    """Carga el parquet y valida el esquema antes de tocar nada."""
    
    df = pl.read_csv(path) if not path.exists() else pl.read_parquet(path)
    df_pd = df.to_pandas()
    missing = [c for c in REQUIRED_RAW if c not in df_pd.columns]
    if missing:
        raise KeyError(f"Contrato de esquema violado. Faltan: {missing}")
    return df_pd


def build_design(train_f, test_f):
    """Estandariza con momentos del TRAIN y crea dummies en ambos sets."""
    
    mu = {c: train_f[c].mean() for c in CONTINUAS}
    sd = {c: train_f[c].std() for c in CONTINUAS}
    for df_ in (train_f, test_f):
        # Z-score con momentos externos (anti-leakage)
        for raw, z in CONTINUAS.items():
            df_[z] = (df_[raw] - mu[raw]) / sd[raw]
            
        # Dummies con referencia explícita
        df_["contract_1y"] = (df_["Contract"] == "One year").astype(int)
        df_["contract_2y"] = (df_["Contract"] == "Two year").astype(int)
        df_["internet_dsl"] = (df_["InternetService"] == "DSL").astype(int)
        df_["internet_fiber"] = (df_["InternetService"] == "Fiber optic").astype(int)
        df_["security_yes"] = (df_["OnlineSecurity"] == "Yes").astype(int)
        df_["support_yes"] = (df_["TechSupport"] == "Yes").astype(int)
    return train_f, test_f

def hosmer_lemeshow(y_true: np.ndarray, p_hat: np.ndarray, g: int = 10):
    """Calibración por deciles de riesgo. H0: el modelo calibra bien.
    Estadístico ~ chi2(g-2)."""
    bins = np.quantile(p_hat, np.linspace(0, 1, g + 1))
    groups = np.digitize(p_hat, bins[1:-1])
    chi2 = 0.0
    for k in range(g):
        mask = groups == k
        n_k = mask.sum()
        if n_k == 0:
            continue
        o_k = y_true[mask].sum()          # observados
        e_k = p_hat[mask].sum()           # esperados
        if e_k > 0 and (n_k - e_k) > 0:
            chi2 += (o_k - e_k) ** 2 * (1 / e_k + 1 / (n_k - e_k))
    return chi2, stats.chi2.sf(chi2, df=g - 2)

def main() -> None:
    df = load_and_guard(DATA_PATH)

    # Split estratificado 70/30
    train_f, test_f = train_test_split(df, test_size=0.30,
                                       random_state=42,
                                       stratify=df["churn_bin"])
    train_f, test_f = build_design(train_f, test_f)

    y_tr = train_f["churn_bin"].to_numpy()
    y_te = test_f["churn_bin"].to_numpy()

    # M1: efectos principales 
    X_tr = sm.add_constant(train_f[REGRESSORS])
    m1 = sm.Logit(y_tr, X_tr).fit(disp=0)

    # M2: + interacción Contract x Charge
    
    X_tr_int = X_tr.copy()
    X_tr_int["c1y_charges"] = X_tr["contract_1y"] * X_tr["charges_z"]
    X_tr_int["c2y_charges"] = X_tr["contract_2y"] * X_tr["charges_z"]
    m2 = sm.Logit(y_tr, X_tr_int).fit(disp=0)
    lr_stat = -2 * (m1.llf - m2.llf)
    p_lr = stats.chi2.sf(lr_stat, df=2)

    # Predicción fuera de muestra (TEST)
    
    X_te = sm.add_constant(test_f[REGRESSORS])
    p_hat = m1.predict(X_te).to_numpy()
    y_pred = (p_hat >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, y_pred).ravel()
    hl_stat, p_hl = hosmer_lemeshow(y_te, p_hat)

    print(f"FASE 3.5 — DIAGNÓSTICO OOS | n_train={len(y_tr)} n_test={len(y_te)}")
    print(f"[DISCRIMINACIÓN] AUC-ROC = {roc_auc_score(y_te, p_hat):.4f}")
    print(f"[CLASIFICACIÓN @0.5] Acc={accuracy_score(y_te, y_pred):.4f} "
          f"Prec={precision_score(y_te, y_pred):.4f} "
          f"Rec={recall_score(y_te, y_pred):.4f} "
          f"F1={f1_score(y_te, y_pred):.4f}")
    print(f"[MATRIZ] TN={tn} FP={fp} FN={fn} TP={tp} "
          f"| Espec={tn / (tn + fp):.4f}")
    print(f"[CALIBRACIÓN] HL chi2={hl_stat:.2f} p={p_hl:.4f} "
          f"| media_pred={p_hat.mean():.4f} vs media_obs={y_te.mean():.4f}")
    print(f"[INTERACCIÓN] LR={lr_stat:.2f} df=2 p={p_lr:.4e} "
          f"(McFadden M1={m1.prsquared:.4f} vs M2={m2.prsquared:.4f})")
    print("[VEREDICTO INTERACCIÓN]",
          "El efecto del cargo DEPENDE del contrato: la caída del decil 10 "
          "queda explicada (cargos altos con contrato largo no fugan)."
          if p_lr < 0.05 else
          "Sin evidencia de interacción; la anomalía del decil 10 requiere "
          "otra explicación.")

if __name__ == "__main__":
    main()