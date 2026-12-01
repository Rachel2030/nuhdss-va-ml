"""Paths, global settings and shared helpers for the Python pipeline.

All analysis settings are defined here (see docs/methods.md).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression

# ---- Paths -------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "Verbalautopsy_2002-2015_NUHDSS.dta"
OUT_DIR = ROOT / "outputs" / "python"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"
MODEL_DIR = OUT_DIR / "models"
for d in (OUT_DIR, FIG_DIR, TAB_DIR, MODEL_DIR):
    d.mkdir(parents=True, exist_ok=True)
ANALYTIC_FILE = OUT_DIR / "analytic_data.pkl"

# ---- Global settings ---------------------------------------------------------
SEED = 2025              # single seed for split, folds, oversampling and Random Forest
TEST_PROP = 0.20         # 80/20 stratified train/test split
N_FOLDS = 5              # stratified k-fold CV for tuning
MIN_POSITIVES = 5        # drop binary predictors reported for fewer than 5 deaths
CORR_CUTOFF = 0.90       # drop one of any predictor pair with |r| > 0.90
RF_TREES = 300
RF_DEPTHS = [8, 12, None]            # None = unrestricted
RIDGE_C = [0.01, 0.1, 1, 10]         # inverse regularisation strength
ENET_C = [0.1, 1, 10]
ENET_L1_RATIO = [0.2, 0.5, 0.8]
MAX_ITER = 5000
# The manuscript oversamples the training set and then tunes by CV on it.
# False reproduces that procedure; True oversamples inside each CV training fold only,
# which avoids optimistic CV estimates (recommended for future work).
OVERSAMPLE_IN_CV = False

CLASSES_6 = ["Communicable", "TB/AIDS", "NCD", "Neonatal", "External", "Maternal"]
CLASSES_4 = ["Communicable (incl. TB/AIDS)", "NCD", "Neonatal", "Maternal & external"]
AGE_GROUPS = ["Neonate (0-28d)", "Infant (<1y)", "1-4", "5-14", "15-24", "25-34",
              "35-44", "45-54", "55-64", "65+"]

# ---- Helpers -----------------------------------------------------------------
_SK_NEW = tuple(int(x) for x in sklearn.__version__.split(".")[:2]) >= (1, 8)


def logistic(kind, C=1.0, l1_ratio=None, seed=SEED):
    """Multinomial logistic regression that works across scikit-learn versions.

    kind: "none" (unpenalised), "l2" (ridge) or "elasticnet".
    """
    common = dict(max_iter=MAX_ITER, random_state=seed)
    if kind == "none":
        return (LogisticRegression(C=np.inf, **common) if _SK_NEW
                else LogisticRegression(penalty=None, **common))
    if kind == "l2":
        return (LogisticRegression(C=C, l1_ratio=0.0, **common) if _SK_NEW
                else LogisticRegression(penalty="l2", C=C, **common))
    if kind == "elasticnet":
        return (LogisticRegression(C=C, l1_ratio=l1_ratio, solver="saga", **common) if _SK_NEW
                else LogisticRegression(penalty="elasticnet", C=C, l1_ratio=l1_ratio,
                                        solver="saga", **common))
    raise ValueError(kind)


def oversample_index(y, seed=SEED):
    """Random oversampling with replacement of every class up to the largest class size.

    Returns positional indices into y (original rows first, then duplicates).
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    n_max = counts.max()
    idx = []
    for k in classes:
        pos = np.flatnonzero(y == k)
        idx.append(pos)
        if len(pos) < n_max:
            idx.append(rng.choice(pos, size=n_max - len(pos), replace=True))
    return np.concatenate(idx)


def predictor_matrix(df):
    """Design matrix: dummy-coded sex, settlement and age group, numeric year, binary indicators."""
    cat = pd.get_dummies(df[["sex", "settlement", "age_group"]], drop_first=True, dtype=float)
    bin_cols = [c for c in df.columns if c.startswith(("sx_", "hx_"))]
    return pd.concat([cat, df[["year"]].astype(float), df[bin_cols].astype(float)], axis=1)
