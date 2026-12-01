"""05 - Robustness check: repeat training with the coarse four-category scheme and
compare multinomial LR and Random Forest with the six-category results (Figure 11)."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import ANALYTIC_FILE, FIG_DIR, MODEL_DIR, TAB_DIR
from modeling import MODEL_LABELS, evaluate, fit_all_models

sns.set_theme(style="whitegrid", font_scale=0.9)
dat = pd.read_pickle(ANALYTIC_FILE)
res4 = fit_all_models(dat, "cause4", "4-class")
joblib.dump(res4, MODEL_DIR / "models_4class.joblib")
res6 = joblib.load(MODEL_DIR / "models_6class.joblib")

rows = [{"scheme": r["label"], "model": MODEL_LABELS[m], **evaluate(r, m)[0]}
        for m in ("multinomial", "random_forest") for r in (res6, res4)]
comp = pd.DataFrame(rows)
comp.round(3).to_csv(TAB_DIR / "robustness_6v4class.csv", index=False)
print(comp.round(3).to_string(index=False))

metrics = {"accuracy": "Accuracy", "kappa": "Kappa", "balanced_accuracy": "Balanced accuracy",
           "f1_macro": "F1 (macro)"}
long = comp.melt(id_vars=["scheme", "model"], value_vars=list(metrics), var_name="metric")
long["metric"] = long["metric"].map(metrics)
g = sns.catplot(data=long, kind="bar", x="metric", y="value", hue="scheme", col="model",
                palette={"6-class": "#4e79a7", "4-class": "#f28e2b"}, height=4.5, aspect=1.1)
for ax in g.axes.flat:
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=7)
    ax.set_ylim(0, 1.05); ax.set_xlabel(""); ax.set_ylabel("")
g.set_titles("{col_name}")
g.figure.suptitle("Primary 6-class vs coarse 4-class robustness scheme", x=0.01, ha="left", y=1.02)
g.figure.savefig(FIG_DIR / "fig11_robustness_4class.png", dpi=300, facecolor="white", bbox_inches="tight")
