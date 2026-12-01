"""02 - Exploratory data analysis: Table 1, Figures 1-4, and InterVA vs physician
agreement (Figure 5)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import AGE_GROUPS, ANALYTIC_FILE, CLASSES_6, FIG_DIR, TAB_DIR
from modeling import classification_metrics

sns.set_theme(style="whitegrid", font_scale=0.9)
dat = pd.read_pickle(ANALYTIC_FILE)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, facecolor="white")
    plt.close(fig)


# ---- Table 1 -----------------------------------------------------------------
g = dat.groupby("cause", observed=False)
tab1 = pd.DataFrame({
    "n": g.size(),
    "median_age": g["age_years"].median(),
    "q1": g["age_years"].quantile(.25),
    "q3": g["age_years"].quantile(.75),
    "female_pct": g["sex"].apply(lambda s: 100 * (s == "Female").mean()),
    "korogocho_pct": g["settlement"].apply(lambda s: 100 * (s == "Korogocho").mean()),
})
tab1["pct"] = 100 * tab1["n"] / tab1["n"].sum()
table1 = pd.DataFrame({
    "Category": tab1.index,
    "N (%)": [f"{n:,} ({p:.1f}%)" for n, p in zip(tab1.n, tab1.pct)],
    "Median age, yrs (IQR)": [f"{m:g} ({a:g}-{b:g})" for m, a, b in zip(tab1.median_age, tab1.q1, tab1.q3)],
    "Female, %": tab1.female_pct.round(1).values,
    "Korogocho, %": tab1.korogocho_pct.round(1).values,
})
table1.to_csv(TAB_DIR / "table1_sample_characteristics.csv", index=False)
print(table1.to_string(index=False))

# ---- Figure 1: cause distribution --------------------------------------------
counts = dat["cause"].value_counts().reindex(CLASSES_6)
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(counts.index[::-1], counts.values[::-1], color="#2a78d6")
for i, v in enumerate(counts.values[::-1]):
    ax.text(v, i, f"  {v:,} ({100 * v / counts.sum():.1f}%)", va="center")
ax.set_xlim(0, counts.max() * 1.25)
ax.set_xlabel("Number of deaths")
ax.set_title(f"Physician-assigned cause of death, openVA-aligned 6-class scheme (N = {len(dat):,})", loc="left")
save(fig, "fig1_cause_distribution")

# ---- Figure 2: age-group composition -----------------------------------------
age = pd.crosstab(dat["cause"], dat["age_group"], normalize="index").reindex(columns=AGE_GROUPS, fill_value=0)
fig, ax = plt.subplots(figsize=(9, 5))
age.plot(kind="bar", stacked=True, ax=ax, colormap="plasma", width=0.7)
ax.set_ylabel("Share of deaths"); ax.set_xlabel("")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
ax.legend(title="Age group", bbox_to_anchor=(1.01, 1), loc="upper left")
ax.set_title("Age-group composition within each cause-of-death category", loc="left")
plt.setp(ax.get_xticklabels(), rotation=0)
save(fig, "fig2_age_by_cause")

# ---- Figure 3: symptom / illness-history prevalence --------------------------
bin_vars = sorted(c for c in dat.columns if c.startswith(("sx_", "hx_")))
prev = 100 * dat.groupby("cause", observed=False)[bin_vars].mean().T
fig, ax = plt.subplots(figsize=(8, 10))
sns.heatmap(prev, cmap="Blues", annot=True, fmt=".0f", annot_kws={"size": 7},
            cbar_kws={"label": "%"}, linewidths=0.5, ax=ax)
ax.set_xlabel(""); ax.set_ylabel("")
ax.set_title("Reported symptom (sx_) and illness-history (hx_) prevalence by cause", loc="left")
save(fig, "fig3_symptom_prevalence")

# ---- Figure 4: sex and settlement --------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
for ax, (col, title, colors) in zip(axes, [("settlement", "Settlement", ["#f28e2b", "#59a14f"]),
                                           ("sex", "Sex", ["#e15759", "#4e79a7"])]):
    pd.crosstab(dat["cause"], dat[col], normalize="index").plot(
        kind="bar", stacked=True, ax=ax, color=colors, width=0.7)
    ax.set_title(title); ax.set_xlabel("")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.legend(title=None)
axes[0].set_ylabel("Share of deaths")
fig.suptitle("Sex and settlement composition by cause", x=0.01, ha="left")
save(fig, "fig4_sex_settlement")

# ---- InterVA vs physician agreement (Figure 5) ---------------------------------
n_total = len(dat)
n_indet = int((dat["interva"] == "Indeterminate").sum())
cl = dat[dat["interva"] != "Indeterminate"]
agreement = float((cl["interva"].astype(str) == cl["cause"].astype(str)).mean())
onehot = pd.get_dummies(cl["interva"].astype(str)).reindex(columns=CLASSES_6, fill_value=0).astype(float)
kappa = classification_metrics(cl["cause"].astype(str), cl["interva"].astype(str), onehot)[0]["kappa"]
summary = pd.DataFrame([{
    "physician_definitive_deaths": n_total,
    "interva_indeterminate_n": n_indet,
    "interva_indeterminate_pct": round(100 * n_indet / n_total, 1),
    "both_classifiable_n": len(cl),
    "agreement_pct": round(100 * agreement, 1),
    "cohen_kappa": round(kappa, 3)}])
summary.to_csv(TAB_DIR / "interva_agreement_summary.csv", index=False)
print(summary.to_string(index=False))

xt = pd.crosstab(pd.Categorical(cl["cause"].astype(str), CLASSES_6),
                 pd.Categorical(cl["interva"].astype(str), CLASSES_6), dropna=False)
xt.index.name, xt.columns.name = "cause", "interva"
row_pct = 100 * xt.div(xt.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
(xt.stack().rename("n").to_frame().join(row_pct.stack().rename("row_pct"))
   .reset_index().to_csv(TAB_DIR / "interva_vs_physician_crosstab.csv", index=False))
fig, ax = plt.subplots(figsize=(8, 5.5))
sns.heatmap(row_pct, cmap="Blues", vmin=0, vmax=100, annot=True, fmt=".0f",
            cbar_kws={"label": "Row %"}, linewidths=0.5, ax=ax)
ax.set_xlabel("InterVA top cause (icodbroad_1)"); ax.set_ylabel("Physician consensus")
ax.set_title(f"Agreement between InterVA and physician consensus ({100 * agreement:.1f}% overall)", loc="left")
plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
save(fig, "fig5_interva_agreement")
