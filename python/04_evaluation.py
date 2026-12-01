"""04 - Held-out test evaluation (Figures 6-8) and interpretability (Figures 9-10)."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import FIG_DIR, MODEL_DIR, TAB_DIR
from modeling import MODEL_LABELS, evaluate

sns.set_theme(style="whitegrid", font_scale=0.9)
res = joblib.load(MODEL_DIR / "models_6class.joblib")
PALETTE = ["#4e79a7", "#76b7b2", "#59a14f", "#e15759"]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, facecolor="white")
    plt.close(fig)


overall, by_class, cms = [], [], {}
for name, label in MODEL_LABELS.items():
    o, b, cm = evaluate(res, name)
    overall.append({"model": label, "cv_accuracy": res["models"][name]["cv_accuracy"], **o})
    by_class.append(b.assign(model=label))
    cms[label] = cm
overall = pd.DataFrame(overall)
by_class = pd.concat(by_class)[["model", "class", "n", "precision", "recall", "f1", "specificity", "auc"]]
overall.round(3).to_csv(TAB_DIR / "test_performance_6class.csv", index=False)
by_class.round(3).to_csv(TAB_DIR / "class_performance_6class.csv", index=False)
print(overall.round(3).to_string(index=False))

# ---- Figure 6: performance across models -------------------------------------
metrics = {"accuracy": "Accuracy", "kappa": "Kappa", "f1_macro": "F1 (macro)",
           "recall_macro": "Sensitivity (macro)", "specificity_macro": "Specificity (macro)",
           "balanced_accuracy": "Balanced accuracy", "roc_auc_ovr_macro": "ROC-AUC (OvR)"}
long = overall.melt(id_vars="model", value_vars=list(metrics), var_name="metric")
long["metric"] = long["metric"].map(metrics)
fig, ax = plt.subplots(figsize=(10, 5))
sns.barplot(data=long, x="metric", y="value", hue="model", palette=PALETTE, ax=ax)
for c in ax.containers:
    ax.bar_label(c, fmt="%.2f", fontsize=6, padding=1)
ax.set_ylim(0, 1.05); ax.set_xlabel(""); ax.set_ylabel("")
ax.legend(title=None, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12))
ax.set_title(f"Held-out test performance (6-class, natural class distribution, n = {len(res['y_test'])})",
             loc="left", pad=28)
plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
save(fig, "fig6_test_performance")

# ---- Figure 7: log loss and CV-to-test gap -------------------------------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5))
sns.barplot(data=overall, x="model", y="log_loss", color="#9c755f", ax=a1)
a1.bar_label(a1.containers[0], fmt="%.3f", fontsize=7)
a1.set_title("Probability calibration (log loss, lower is better)"); a1.set_xlabel(""); a1.set_ylabel("")
gap = overall.melt(id_vars="model", value_vars=["cv_accuracy", "accuracy"], var_name="set")
gap["set"] = gap["set"].map({"cv_accuracy": "CV accuracy", "accuracy": "Test accuracy"})
sns.barplot(data=gap, x="model", y="value", hue="set", palette=["#bab0ac", "#4e79a7"], ax=a2)
for c in a2.containers:
    a2.bar_label(c, fmt="%.3f", fontsize=7)
a2.set_title("Cross-validation vs held-out test accuracy"); a2.set_xlabel(""); a2.set_ylabel("")
a2.legend(title=None)
for a in (a1, a2):
    plt.setp(a.get_xticklabels(), rotation=20, ha="right")
save(fig, "fig7_logloss_cv_gap")

# ---- Figure 8: row-normalised confusion matrices --------------------------------
rows = []
fig, axes = plt.subplots(2, 2, figsize=(11, 9))
for ax, (label, cm) in zip(axes.flat, cms.items()):
    norm = cm.div(cm.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    sns.heatmap(norm, cmap="Blues", vmin=0, vmax=1, annot=True, fmt=".2f", cbar=False,
                linewidths=0.5, ax=ax, annot_kws={"size": 7})
    ax.set_title(label); ax.set_xlabel("Predicted"); ax.set_ylabel("Physician consensus")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    rows.append(cm.stack().rename("n").to_frame().join(norm.stack().rename("row_pct"))
                .reset_index().assign(model=label))
pd.concat(rows).to_csv(TAB_DIR / "confusion_matrices_6class.csv", index=False)
fig.suptitle("Confusion matrices on the held-out test set (row-normalised)", x=0.01, ha="left")
save(fig, "fig8_confusion_matrices")

# ---- Figure 9: Random Forest Gini importance ------------------------------------
rf = res["models"]["random_forest"]["model"]
imp = (pd.DataFrame({"variable": res["feature_names"], "importance": rf.feature_importances_})
       .sort_values("importance", ascending=False))
imp.to_csv(TAB_DIR / "rf_variable_importance.csv", index=False)
top = imp.head(15)[::-1]
fig, ax = plt.subplots(figsize=(7, 5.5))
ax.barh(top["variable"], top["importance"], color="#e15759")
ax.set_xlabel("Mean decrease in Gini impurity")
ax.set_title("Top 15 predictors, Random Forest (Gini importance)", loc="left")
save(fig, "fig9_rf_importance")

# ---- Figure 10: standardised multinomial coefficients ----------------------------
# Coefficients from the multinomial model fitted on standardised predictors
# (scikit-learn's symmetric softmax parameterisation: one coefficient vector per class).
lr = res["models"]["multinomial"]["model"][-1]
coef = pd.DataFrame(lr.coef_, index=lr.classes_, columns=res["feature_names"])
coef_long = coef.stack().rename("coef").rename_axis(["class", "variable"]).reset_index()
coef_long.to_csv(TAB_DIR / "multinomial_standardised_coefficients.csv", index=False)
classes = res["classes"]
fig, axes = plt.subplots(2, 3, figsize=(12, 7))
for ax, k in zip(axes.flat, classes):
    d = coef_long[coef_long["class"] == k].assign(a=lambda x: x.coef.abs()).nlargest(7, "a").sort_values("coef")
    ax.barh(d["variable"], d["coef"], color=np.where(d["coef"] > 0, "#4e79a7", "#e15759"))
    ax.set_title(k); ax.axvline(0, color="grey", lw=0.8)
for ax in axes.flat[len(classes):]:
    ax.axis("off")
fig.supxlabel("Standardised coefficient (log-odds scale)")
fig.suptitle("Top 7 predictors by standardised coefficient, per class (multinomial LR)", x=0.01, ha="left")
save(fig, "fig10_multinomial_coefficients")
