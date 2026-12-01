"""Model definitions, tuning, final fitting and evaluation metrics (scikit-learn)."""
import itertools

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import (ENET_C, ENET_L1_RATIO, N_FOLDS, OVERSAMPLE_IN_CV, RF_DEPTHS, RF_TREES,
                    RIDGE_C, SEED, TEST_PROP, logistic, oversample_index, predictor_matrix)

MODEL_LABELS = {"multinomial": "Multinomial LR", "ridge": "Ridge LR",
                "elastic_net": "Elastic-net LR", "random_forest": "Random Forest"}

# Candidate hyperparameters for each model family
GRIDS = {
    "multinomial": [{}],
    "ridge": [{"C": c} for c in RIDGE_C],
    "elastic_net": [{"C": c, "l1_ratio": a} for c, a in itertools.product(ENET_C, ENET_L1_RATIO)],
    "random_forest": [{"max_depth": d} for d in RF_DEPTHS],
}


def build_model(name, params):
    """Logistic models are fitted on standardised predictors; Random Forest on raw predictors."""
    if name == "multinomial":
        return make_pipeline(StandardScaler(), logistic("none"))
    if name == "ridge":
        return make_pipeline(StandardScaler(), logistic("l2", C=params["C"]))
    if name == "elastic_net":
        return make_pipeline(StandardScaler(),
                             logistic("elasticnet", C=params["C"], l1_ratio=params["l1_ratio"]))
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=RF_TREES, max_features="sqrt",
                                      max_depth=params["max_depth"], criterion="gini",
                                      random_state=SEED, n_jobs=-1)
    raise ValueError(name)


def fit_all_models(df, outcome, label):
    """Stratified split, oversampling, stratified k-fold tuning and final fits."""
    X = predictor_matrix(df)
    y = df[outcome].astype(str).to_numpy()
    classes = [c for c in df[outcome].cat.categories if c in set(y)]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_PROP, stratify=y, random_state=SEED)
    print(f"[{label}] train n = {len(y_train)}, test n = {len(y_test)}")

    os_idx = oversample_index(y_train, SEED)
    X_os, y_os = X_train.iloc[os_idx], y_train[os_idx]
    # Data used for tuning: oversampled training set (manuscript), or raw training set
    # with oversampling applied inside each training fold (OVERSAMPLE_IN_CV = True)
    X_cv, y_cv = (X_train, y_train) if OVERSAMPLE_IN_CV else (X_os, y_os)
    folds = list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(X_cv, y_cv))

    cv_rows, models = [], {}
    for name, grid in GRIDS.items():
        results = []
        for g, params in enumerate(grid):
            accs = []
            for f, (tr, va) in enumerate(folds):
                Xtr, ytr = X_cv.iloc[tr], y_cv[tr]
                if OVERSAMPLE_IN_CV:
                    o = oversample_index(ytr, SEED + f + 1)
                    Xtr, ytr = Xtr.iloc[o], ytr[o]
                m = build_model(name, params).fit(Xtr, ytr)
                accs.append(np.mean(m.predict(X_cv.iloc[va]) == y_cv[va]))
            results.append({"scheme": label, "model": name, "grid_id": g,
                            "params": "; ".join(f"{k}={v}" for k, v in params.items()) or "none",
                            "cv_accuracy": np.mean(accs), "cv_sd": np.std(accs, ddof=1)})
        res = pd.DataFrame(results)
        best = int(res["cv_accuracy"].idxmax())
        res["selected"] = res.index == best
        cv_rows.append(res)
        print(f"[{label}] {name:<13} best {res.loc[best, 'params']}  CV acc = {res.loc[best, 'cv_accuracy']:.3f}")
        model = build_model(name, grid[best]).fit(X_os, y_os)     # final fit on full oversampled training set
        models[name] = {"model": model, "params": grid[best],
                        "cv_accuracy": float(res.loc[best, "cv_accuracy"])}

    return {"label": label, "classes": classes, "feature_names": list(X.columns),
            "X_test": X_test, "y_test": y_test, "models": models,
            "cv": pd.concat(cv_rows, ignore_index=True)}


def predict_proba(model, X, classes):
    """Class probabilities with columns ordered as `classes`."""
    p = pd.DataFrame(model.predict_proba(X), columns=model.classes_, index=X.index)
    return p.reindex(columns=classes, fill_value=0.0)


def classification_metrics(truth, pred, prob):
    """Metrics reported in the manuscript.

    prob: DataFrame of class probabilities (columns = classes). Precision is 0 for a class
    that is never predicted (scikit-learn zero_division=0). Balanced accuracy is the mean of
    macro sensitivity and macro specificity, as defined in the manuscript.
    """
    classes = list(prob.columns)
    truth, pred = np.asarray(truth), np.asarray(pred)
    cm = pd.crosstab(pd.Categorical(truth, classes), pd.Categorical(pred, classes),
                     rownames=["truth"], colnames=["pred"], dropna=False)
    cmv = cm.to_numpy().astype(float)
    n = cmv.sum()
    tp = np.diag(cmv); fp = cmv.sum(axis=0) - tp; fn = cmv.sum(axis=1) - tp; tn = n - tp - fp - fn
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(tp + fp == 0, 0, tp / (tp + fp))
        recall = np.where(tp + fn == 0, 0, tp / (tp + fn))
        f1 = np.where(precision + recall == 0, 0, 2 * precision * recall / (precision + recall))
        specificity = tn / (tn + fp)
    po = tp.sum() / n
    pe = (cmv.sum(axis=1) * cmv.sum(axis=0)).sum() / n ** 2
    auc = np.array([roc_auc_score(truth == k, prob[k]) if 0 < (truth == k).sum() < n else np.nan
                    for k in classes])
    p_true = prob.to_numpy()[np.arange(len(truth)), [classes.index(t) for t in truth]]
    overall = {
        "accuracy": po,
        "kappa": (po - pe) / (1 - pe),
        "precision_macro": precision.mean(),
        "recall_macro": recall.mean(),
        "f1_macro": f1.mean(),
        "specificity_macro": specificity.mean(),
        "balanced_accuracy": (recall.mean() + specificity.mean()) / 2,
        "roc_auc_ovr_macro": np.nanmean(auc),
        "log_loss": -np.mean(np.log(np.clip(p_true, 1e-15, 1 - 1e-15))),
    }
    by_class = pd.DataFrame({"class": classes, "n": cmv.sum(axis=1).astype(int), "precision": precision,
                             "recall": recall, "f1": f1, "specificity": specificity, "auc": auc})
    return overall, by_class, cm


def evaluate(res, name):
    m = res["models"][name]["model"]
    prob = predict_proba(m, res["X_test"], res["classes"])
    pred = prob.idxmax(axis=1).to_numpy()
    return classification_metrics(res["y_test"], pred, prob)
