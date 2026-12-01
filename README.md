# Machine learning for verbal-autopsy cause-of-death classification (NUHDSS)

Python and R code accompanying the manuscript:

> **Machine Learning Approaches for Verbal-Autopsy Cause-of-Death Classification: Evidence from the Nairobi Urban Health and Demographic Surveillance System (NUHDSS)**
> Odhiambo R, et al. (submitted to *PLOS ONE*).

The analysis in the manuscript was carried out in **Python (scikit-learn)**; the Python pipeline in `python/` is the primary implementation. An equivalent R implementation in `R/` is provided so the analysis can also be reproduced in R.

The pipeline:

1. derives the analytic sample from the NUHDSS verbal autopsy (VA) file;
2. maps physician-assigned causes to the six-category openVA / GBD broad-cause scheme (Communicable, TB/AIDS, NCD, Neonatal, External, Maternal);
3. quantifies agreement between the InterVA top cause and the physician-consensus cause;
4. trains and tunes four classifiers: multinomial logistic regression, ridge logistic regression, elastic-net logistic regression and Random Forest;
5. evaluates the classifiers on a held-out test set that keeps the natural class distribution;
6. reports variable importance and standardised coefficients;
7. repeats the main comparison with a coarser four-category scheme as a robustness check.

---

## Repository structure

```
nuhdss-va-ml/
├── README.md                    <- this file
├── CITATION.cff                 <- citation metadata
├── LICENSE                      <- MIT licence (code only)
├── requirements.txt             <- Python package requirements
├── python/                      <- PRIMARY PIPELINE (Python / scikit-learn)
│   ├── config.py                <- paths, settings, shared helpers
│   ├── modeling.py              <- model definitions, CV tuning, metrics
│   ├── 01_data_cleaning.py      <- sample definition, cause mapping, predictors
│   ├── 02_eda.py                <- Table 1, Figures 1–4, InterVA agreement (Figure 5)
│   ├── 03_model_training.py     <- split, oversampling, CV tuning, final models
│   ├── 04_evaluation.py         <- test-set metrics (Figures 6–8), interpretability (Figures 9–10)
│   ├── 05_robustness_4class.py  <- four-category robustness check, Figure 11
│   └── run_all.py               <- runs the full Python pipeline
├── R/                           <- equivalent R implementation
│   ├── 00_setup.R               <- packages, paths, settings, helper functions
│   ├── 01_data_preparation.R    <- sample definition, cause mapping, predictors
│   ├── 02_descriptives.R        <- Table 1, Figures 1–4
│   ├── 03_interva_agreement.R   <- InterVA vs physician agreement, Figure 5
│   ├── 04_model_training.R      <- split, oversampling, CV tuning, final models
│   ├── 05_evaluation.R          <- test-set metrics, Figures 6–8
│   ├── 06_interpretability.R    <- RF importance and coefficients, Figures 9–10
│   └── 07_robustness_4class.R   <- four-category robustness check, Figure 11
├── run_all.R                    <- runs the full R pipeline
├── install_packages.R           <- installs required R packages
├── docs/
│   ├── methods.md               <- step-by-step description of the analysis
│   └── data_dictionary.md       <- variables used and how they were coded
├── data/
│   └── README.md                <- how to obtain the data (data are not included)
└── outputs/                     <- created when the pipelines run
    ├── python/{figures,tables,models}
    ├── figures/  tables/  models/   (R)
```

## Requirements

**Python (primary):** Python ≥ 3.9 with `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`, `joblib`.

```bash
pip install -r requirements.txt
```

**R (optional):** R ≥ 4.2 with `haven`, `dplyr`, `tidyr`, `forcats`, `readr`, `purrr`, `tibble`, `ggplot2`, `scales`, `nnet`, `glmnet`, `ranger`, `caret`, `pROC`.

```r
source("install_packages.R")
```

## Data

The data are **not** included in this repository. They are owned by the African Population and Health Research Center (APHRC) and are available to registered users through the [APHRC Microdata Portal](https://microdataportal.aphrc.org) after approval of a data request. See [`data/README.md`](data/README.md).

Place the file `Verbalautopsy_2002-2015_NUHDSS.dta` in the `data/` folder before running the code.

## How to run

From the repository root:

```bash
python python/run_all.py      # Python pipeline -> outputs/python/
Rscript run_all.R             # R pipeline      -> outputs/
```

Scripts can also be run one at a time in numerical order (each reads the outputs of the previous one). The Python pipeline takes a few minutes on a standard laptop; most of the time is spent on cross-validation of the elastic-net and Random Forest models.

## Outputs and link to the manuscript

Both pipelines write files with the same names (Python: `outputs/python/…`; R: `outputs/…`).

| Output | Manuscript |
|---|---|
| `tables/table1_sample_characteristics.csv` | Table 1 |
| `figures/fig1_cause_distribution.png` | Figure 1 |
| `figures/fig2_age_by_cause.png` | Figure 2 |
| `figures/fig3_symptom_prevalence.png` | Figure 3 |
| `figures/fig4_sex_settlement.png` | Figure 4 |
| `tables/interva_agreement_summary.csv`, `tables/interva_vs_physician_crosstab.csv`, `figures/fig5_interva_agreement.png` | InterVA agreement, Figure 5 |
| `tables/test_performance_6class.csv`, `figures/fig6_test_performance.png` | Model comparison, Figure 6 |
| `figures/fig7_logloss_cv_gap.png` | Figure 7 |
| `tables/confusion_matrices_6class.csv`, `figures/fig8_confusion_matrices.png` | Figure 8 |
| `tables/rf_variable_importance.csv`, `figures/fig9_rf_importance.png` | Figure 9 |
| `tables/multinomial_standardised_coefficients.csv`, `figures/fig10_multinomial_coefficients.png` | Figure 10 |
| `tables/robustness_6v4class.csv`, `figures/fig11_robustness_4class.png` | Figure 11 |
| `tables/class_performance_6class.csv` | Class-level performance |
| `tables/cv_results_6class.csv` | Hyperparameter tuning results |
| `tables/dropped_predictors.csv` | Predictors removed in preprocessing |
| `python/environment.txt`, `sessionInfo.txt` | Python / R and package versions used |

## Reproducibility notes

* All random steps use a single seed (`SEED`, set in `python/config.py` and `R/00_setup.R`).
* All analysis settings (test proportion, folds, tuning grids, filtering thresholds) are defined in one place per language: `python/config.py` and `R/00_setup.R`.
* `OVERSAMPLE_IN_CV = False` (Python) / `FALSE` (R) reproduces the procedure described in the manuscript: the training set is oversampled first and hyperparameters are then tuned by cross-validation on it. Because duplicated records can then fall in both the training and validation folds, cross-validated accuracy is optimistic, especially for Random Forest. Setting it to `True`/`TRUE` oversamples inside each training fold only and gives an unbiased estimate. The held-out test set is never oversampled in either setting.
* Exact numbers can differ slightly from those reported in the manuscript, and between the Python and R pipelines, because of differences in software versions, solvers and random number generation. See `docs/methods.md` for details of the sample derivation.

## Citation

If you use this code, please cite the manuscript above. Citation metadata is in [`CITATION.cff`](CITATION.cff); GitHub's **Cite this repository** button uses it.

## License

Code: MIT License (see `LICENSE`). The data are subject to APHRC's data sharing policy and are not covered by this licence.

## Contact

Rachel Odhiambo, African Population and Health Research Center (APHRC), Nairobi, Kenya – rodhiambo@aphrc.org
