# Analysis methods

This document describes each step of the analysis. The manuscript analysis was run in Python (scikit-learn, `python/`); an equivalent R implementation is in `R/`. All settings referred to below are defined in `python/config.py` and `R/00_setup.R`.

| Step | Python | R |
|---|---|---|
| Sample, outcome, predictors | `01_data_cleaning.py` | `01_data_preparation.R` |
| Descriptives, InterVA agreement | `02_eda.py` | `02_descriptives.R`, `03_interva_agreement.R` |
| Model training | `03_model_training.py` | `04_model_training.R` |
| Evaluation, interpretability | `04_evaluation.py` | `05_evaluation.R`, `06_interpretability.R` |
| Four-category robustness check | `05_robustness_4class.py` | `07_robustness_4class.R` |

## 1. Data source

The source file is the NUHDSS verbal autopsy extract `Verbalautopsy_2002-2015_NUHDSS.dta` (6,218 deaths, 2002–2016). It contains, for each death:

* demographics: sex, settlement (Korogocho or Viwandani), year of death, age at death and age group;
* 32 symptom indicators (`vau_sx_*`) and 13 illness-history indicators (`vau_illwith_*`);
* the physician-consensus broad immediate cause of death (`pcodbroad_immed_final`);
* the InterVA top-ranked broad cause (`icodbroad_1`).

## 2. Analytic sample (`01_data_preparation.R`)

| Step | Rule | Records |
|---|---|---|
| Source file | – | 6,218 |
| Verbal autopsy conducted, physician cause field present | drop `pcodbroad_immed_final` = 995 (VA not done) or 9999995 (missing) | 5,379 |
| Illness-history module completed | keep records where every `vau_illwith_*` item is answered yes (1) or no (2) | 3,354 |
| Definitive physician cause | drop 991 indeterminate (n = 353) and 994 not yet assigned (n = 234) | **2,767** |

The published analysis reports 3,347 labelled records (350 indeterminate, 234 not yet assigned) and an analytic sample of 2,763. The original extraction script for that sample was not available. The rule above was reconstructed from the source file because it reproduces the published sample most closely: it matches the 234 records with no physician cause exactly, differs by 4 records in the analytic sample, and gives an InterVA agreement of 62.2% compared with the published 62.3%.

Expected class counts with this rule:

| Class | This code | Manuscript |
|---|---|---|
| Communicable | 1,117 | 1,124 |
| TB/AIDS | 721 | 741 |
| NCD | 604 | 585 |
| Neonatal | 182 | 178 |
| External | 102 | 93 |
| Maternal | 41 | 42 |

## 3. Outcome: cause-of-death scheme (`01_data_preparation.R`)

The 18 physician broad-cause codes are mapped to the six openVA/GBD-aligned groups:

| Group | Physician broad-cause codes |
|---|---|
| Communicable | 9 infectious diseases, 17 respiratory tract infections, 14 meningitis, 961 other communicable, 13 malnutrition |
| TB/AIDS | 1 AIDS/HIV, 18 tuberculosis |
| NCD | 4 cardiovascular, 16 malignancies, 2 anaemia, 11 liver disease, 6 diabetes mellitus, 3 asthma, 5 COPD, 962 other NCD |
| Neonatal | 15 neonatal causes |
| External | 10 injuries |
| Maternal | 8 direct obstetric |

For the robustness check, a four-category scheme merges Communicable with TB/AIDS, and External with Maternal ("Maternal & external").

InterVA uses three extra broad codes, mapped as follows: 7 diarrhoeal diseases and 12 malaria go to Communicable, 963 other external cause goes to External, and 992 is treated as Indeterminate.

## 4. Predictors (`01_data_preparation.R`)

* **Demographics:** sex, settlement, year of death (numeric), and age group in 10 bands (neonate 0–28 days, infant <1 year, 1–4, 5–14, 15–24, 25–34, 35–44, 45–54, 55–64, 65+).
* **Symptoms (`sx_*`) and illness history (`hx_*`):** coded 1 if reported as "yes" and 0 otherwise. "No", "don't know", "not in universe" and "missing" are all coded 0.
* **Rare predictors:** indicators reported for fewer than `MIN_POSITIVES` = 5 deaths are dropped.
* **Highly correlated predictors:** one of each pair with |r| > `CORR_CUTOFF` = 0.90 is dropped (`caret::findCorrelation`). With this threshold, symptom and illness-history indicators for the same condition (e.g. TB, HIV/AIDS, malaria, pneumonia; r ≈ 0.7–0.8) are both retained.

Removed predictors are listed in `outputs/tables/dropped_predictors.csv`.

## 5. InterVA agreement (`03_interva_agreement.R`)

Among deaths with a definitive physician cause, the script reports:

* the number and percentage that InterVA classified as indeterminate;
* simple percentage agreement and Cohen's kappa between the InterVA top cause and the physician cause, among deaths that both methods classified;
* a row-percentage cross-tabulation (Figure 5).

## 6. Model training (`04_model_training.R`)

* **Split:** stratified 80/20 train/test split (`caret::createDataPartition`).
* **Class imbalance:** random oversampling with replacement of every class in the training set up to the size of the largest class. The test set keeps its natural distribution.
* **Tuning:** stratified 5-fold cross-validation, selecting on mean accuracy.

| Model | Implementation | Tuning grid |
|---|---|---|
| Model | Python (scikit-learn) | R | Tuning grid |
|---|---|---|---|
| Multinomial logistic regression | `LogisticRegression`, no penalty, standardised predictors | `nnet::multinom`, standardised predictors | none |
| Ridge logistic regression | `LogisticRegression`, L2 penalty | `glmnet`, `alpha = 0` | C ∈ {0.01, 0.1, 1, 10} |
| Elastic-net logistic regression | `LogisticRegression`, elastic-net penalty, `saga` solver | `glmnet`, `alpha` = l1 ratio | C ∈ {0.1, 1, 10} × l1 ratio ∈ {0.2, 0.5, 0.8} |
| Random Forest | `RandomForestClassifier`, 300 trees, `max_features="sqrt"`, Gini | `ranger`, 300 trees, mtry = √p, Gini importance | max depth ∈ {8, 12, unrestricted} |

The penalty is specified as an inverse regularisation strength C, as in scikit-learn. In R it is converted to the glmnet penalty with λ = 1 / (C × n).

Final models are refit on the full oversampled training set with the selected settings.

## 7. Evaluation (`05_evaluation.R`)

Each model is evaluated once on the held-out test set. Metrics reported:

* accuracy and Cohen's kappa;
* macro-averaged precision, recall (sensitivity), F1 and specificity;
* balanced accuracy, defined as in the manuscript as the mean of macro sensitivity and macro specificity;
* one-vs-rest macro ROC-AUC;
* log loss.

Precision is set to 0 for a class the model never predicts. Row-normalised confusion matrices are produced for all four models.

## 8. Interpretability (`06_interpretability.R`)

* **Random Forest:** mean decrease in Gini impurity, top 15 predictors (Figure 9).
* **Multinomial logistic regression:** coefficients on standardised predictors, top 7 by absolute value for each class (Figure 10). scikit-learn estimates one coefficient vector per class (symmetric softmax parameterisation); the R version (`nnet`) reports log-odds relative to the reference class, Communicable.

## 9. Robustness check (`07_robustness_4class.R`)

The full training and tuning procedure is repeated with the four-category scheme for multinomial logistic regression and Random Forest, and compared with the six-category results (Figure 11).
