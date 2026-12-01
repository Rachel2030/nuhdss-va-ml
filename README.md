# Machine learning for verbal-autopsy cause-of-death classification (NUHDSS)

R code accompanying the manuscript:

> **Machine Learning Approaches for Verbal-Autopsy Cause-of-Death Classification: Evidence from the Nairobi Urban Health and Demographic Surveillance System (NUHDSS)**
> Odhiambo R, et al. (submitted to *PLOS ONE*).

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
├── run_all.R                    <- runs the full pipeline
├── install_packages.R           <- installs required R packages
├── CITATION.cff                 <- citation metadata
├── LICENSE                      <- MIT licence (code only)
├── R/
│   ├── 00_setup.R               <- packages, paths, settings, helper functions
│   ├── 01_data_preparation.R    <- sample definition, cause mapping, predictors
│   ├── 02_descriptives.R        <- Table 1, Figures 1–4
│   ├── 03_interva_agreement.R   <- InterVA vs physician agreement, Figure 5
│   ├── 04_model_training.R      <- split, oversampling, CV tuning, final models
│   ├── 05_evaluation.R          <- test-set metrics, Figures 6–8
│   ├── 06_interpretability.R    <- RF importance and coefficients, Figures 9–10
│   └── 07_robustness_4class.R   <- four-category robustness check, Figure 11
├── docs/
│   ├── methods.md               <- step-by-step description of the analysis
│   └── data_dictionary.md       <- variables used and how they were coded
├── data/
│   └── README.md                <- how to obtain the data (data are not included)
└── outputs/                     <- created when the pipeline runs
    ├── figures/
    ├── tables/
    └── models/
```

## Requirements

* R ≥ 4.2
* R packages: `haven`, `dplyr`, `tidyr`, `forcats`, `readr`, `purrr`, `tibble`, `ggplot2`, `scales`, `nnet`, `glmnet`, `ranger`, `caret`, `pROC`

Install them once:

```r
source("install_packages.R")
```

## Data

The data are **not** included in this repository. They are owned by the African Population and Health Research Center (APHRC) and are available to registered users through the [APHRC Microdata Portal](https://microdataportal.aphrc.org) after approval of a data request. See [`data/README.md`](data/README.md).

Place the file `Verbalautopsy_2002-2015_NUHDSS.dta` in the `data/` folder before running the code.

## How to run

From the repository root:

```bash
Rscript run_all.R
```

Or run the scripts in `R/` in numerical order. Each script reads the outputs of the previous ones, so they can also be run individually after `01_data_preparation.R`. The full pipeline takes a few minutes on a standard laptop; most of the time is spent on cross-validation.

## Outputs and link to the manuscript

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
| `sessionInfo.txt` | R and package versions used |

## Reproducibility notes

* All random steps use a single seed (`SEED` in `R/00_setup.R`).
* All analysis settings (test proportion, folds, tuning grids, filtering thresholds) are defined in one place, `R/00_setup.R`.
* `OVERSAMPLE_IN_CV = FALSE` reproduces the procedure described in the manuscript: the training set is oversampled first and hyperparameters are then tuned by cross-validation on it. Because duplicated records can then fall in both the training and validation folds, cross-validated accuracy is optimistic, especially for Random Forest. Setting `OVERSAMPLE_IN_CV = TRUE` oversamples inside each training fold only and gives an unbiased estimate. The held-out test set is never oversampled in either setting.
* Exact numbers can differ slightly from those reported in the manuscript because of differences in software and random number generation. See `docs/methods.md` for details of the sample derivation.

## Citation

If you use this code, please cite the manuscript above. Citation metadata is in [`CITATION.cff`](CITATION.cff); GitHub's **Cite this repository** button uses it.

## License

Code: MIT License (see `LICENSE`). The data are subject to APHRC's data sharing policy and are not covered by this licence.

## Contact

Rachel Odhiambo, African Population and Health Research Center (APHRC), Nairobi, Kenya – rodhiambo@aphrc.org
