"""03 - Model training (six-category scheme).

Stratified 80/20 split, random oversampling of the training set, stratified 5-fold CV
tuning, and final fits for multinomial, ridge and elastic-net logistic regression and
Random Forest. Output: models/models_6class.joblib, tables/cv_results_6class.csv
"""
import joblib
import pandas as pd

from config import ANALYTIC_FILE, MODEL_DIR, TAB_DIR
from modeling import fit_all_models

dat = pd.read_pickle(ANALYTIC_FILE)
res6 = fit_all_models(dat, "cause", "6-class")
joblib.dump(res6, MODEL_DIR / "models_6class.joblib")
res6["cv"].to_csv(TAB_DIR / "cv_results_6class.csv", index=False)
