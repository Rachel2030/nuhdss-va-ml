"""01 - Data cleaning.

Reads the NUHDSS VA file, defines the analytic sample, maps physician causes to the
openVA/GBD six-category scheme (and the four-category robustness scheme), and builds
predictors. Output: outputs/python/analytic_data.pkl, tables/dropped_predictors.csv
"""
import numpy as np
import pandas as pd

from config import (AGE_GROUPS, ANALYTIC_FILE, CLASSES_4, CLASSES_6, CORR_CUTOFF,
                    DATA_FILE, MIN_POSITIVES, TAB_DIR)

raw = pd.read_stata(DATA_FILE, convert_categoricals=False)
print(f"Records in source file: {len(raw)}")

illwith_vars = [c for c in raw.columns if c.startswith("vau_illwith_")]
sx_vars = [c for c in raw.columns if c.startswith("vau_sx_")]

# ---- 1. Completed VA with the illness-history module -------------------------
va = raw[~raw["pcodbroad_immed_final"].isin([995, 9999995])]          # VA not done / missing
va = va[va[illwith_vars].isin([1, 2]).all(axis=1)].copy()            # module completed
print(f"Labelled VA records (illness-history module complete): {len(va)}")
print(f"  physician indeterminate (991): {(va.pcodbroad_immed_final == 991).sum()}")
print(f"  physician COD not yet assigned (994): {(va.pcodbroad_immed_final == 994).sum()}")

# ---- 2. Definitive physician cause only --------------------------------------
va = va[~va["pcodbroad_immed_final"].isin([991, 994])].copy()
print(f"Analytic sample (definitive physician cause): {len(va)}")

# ---- 3. Cause-of-death schemes -----------------------------------------------
MAP_6 = {**{c: "Communicable" for c in (9, 17, 14, 961, 13)},   # infectious, RTI, meningitis, other comm., malnutrition
         **{c: "TB/AIDS" for c in (1, 18)},                      # AIDS/HIV, tuberculosis
         **{c: "NCD" for c in (4, 16, 2, 11, 6, 3, 5, 962)},     # CVD, cancers, anaemia, liver, diabetes, asthma, COPD, other NCD
         15: "Neonatal", 10: "External", 8: "Maternal"}
MAP_INTERVA = {**MAP_6, 7: "Communicable", 12: "Communicable", 963: "External",
               992: "Indeterminate"}
MAP_4 = {"Communicable": CLASSES_4[0], "TB/AIDS": CLASSES_4[0], "NCD": "NCD",
         "Neonatal": "Neonatal", "External": CLASSES_4[3], "Maternal": CLASSES_4[3]}

va["cause"] = pd.Categorical(va["pcodbroad_immed_final"].map(MAP_6), categories=CLASSES_6)
assert va["cause"].notna().all(), "unmapped physician cause codes"
va["cause4"] = pd.Categorical(va["cause"].astype(str).map(MAP_4), categories=CLASSES_4)
va["interva"] = pd.Categorical(va["icodbroad_1"].map(MAP_INTERVA),
                               categories=CLASSES_6 + ["Indeterminate"])
print(va["cause"].value_counts().reindex(CLASSES_6))

# ---- 4. Demographic predictors -----------------------------------------------
def age_band(g):
    if g == -1: return "Neonate (0-28d)"
    if g == 0: return "Infant (<1y)"
    if g == 1: return "1-4"
    if g in (5, 10): return "5-14"
    if g in (15, 20): return "15-24"
    if g in (25, 30): return "25-34"
    if g in (35, 40): return "35-44"
    if g in (45, 50): return "45-54"
    if g in (55, 60): return "55-64"
    if g >= 65: return "65+"   # as in R/01_data_preparation.R
    return np.nan

va["sex"] = va["vau_gender"].map({1: "Female", 2: "Male"})
va["settlement"] = va["vau_slumarea"].map({1: "Korogocho", 2: "Viwandani"})
va["year"] = va["vau_yeardeath"].astype(float)
va["age_years"] = va["vau_agedeath_years"].where(va["vau_agedeath_years"] < 999).astype(float)
va["age_group"] = pd.Categorical(va["vau_agegroupdeath"].map(age_band), categories=AGE_GROUPS)
va = va.dropna(subset=["sex", "settlement", "age_group"])
va = va[va["year"] < 9999995]

# ---- 5. Symptom and illness-history indicators (1 = yes, 0 = otherwise) ------
binary = (va[sx_vars + illwith_vars] == 1).astype(int)
binary.columns = [c.replace("vau_sx_", "sx_").replace("vau_illwith_", "hx_") for c in binary.columns]

rare = binary.columns[binary.sum() < MIN_POSITIVES].tolist()
print(f"Dropped as rare (< {MIN_POSITIVES} deaths): {', '.join(rare) or 'none'}")
binary = binary.drop(columns=rare)


def find_correlation(df, cutoff):
    """Port of caret::findCorrelation: repeatedly drop the variable with the larger mean |r|."""
    corr = df.corr().abs().to_numpy(copy=True)
    np.fill_diagonal(corr, np.nan)
    cols = list(df.columns)
    keep = np.ones(len(cols), bool)
    while True:
        sub = corr[np.ix_(keep, keep)]
        if np.nanmax(sub, initial=0) <= cutoff:
            break
        i, j = np.unravel_index(np.nanargmax(sub), sub.shape)
        idx = np.flatnonzero(keep)
        drop = idx[i] if np.nanmean(sub[i]) >= np.nanmean(sub[j]) else idx[j]
        keep[drop] = False
    return [c for c, k in zip(cols, keep) if not k]


high_cor = find_correlation(binary, CORR_CUTOFF)
print(f"Dropped as highly correlated (|r| > {CORR_CUTOFF}): {', '.join(high_cor) or 'none'}")
binary = binary.drop(columns=high_cor)

analytic = pd.concat([
    va[["cause", "cause4", "interva", "pcodbroad_immed_final", "icodbroad_1",
        "sex", "settlement", "year", "age_years", "age_group"]],
    binary], axis=1).reset_index(drop=True)

pd.DataFrame({"variable": rare + high_cor,
              "reason": ["rare"] * len(rare) + ["highly correlated"] * len(high_cor)}
             ).to_csv(TAB_DIR / "dropped_predictors.csv", index=False)
analytic.to_pickle(ANALYTIC_FILE)
print(f"Saved {len(analytic)} records and {binary.shape[1]} binary predictors.")
