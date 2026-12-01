# Data dictionary

Variables from `Verbalautopsy_2002-2015_NUHDSS.dta` used in the analysis, and the derived variables created by `R/01_data_preparation.R`.

## Source variables

| Source variable | Description | Coding in source | Use |
|---|---|---|---|
| `pcodbroad_immed_final` | Broad immediate cause of death, physician consensus | 18 cause codes (see `docs/methods.md`); 991 indeterminate; 994 not yet assigned; 995 VA not done; 9999995 missing | Outcome (ground truth) |
| `icodbroad_1` | Broad cause of death, InterVA top-ranked | as above, plus 7 diarrhoeal, 12 malaria, 963 other external, 992 indeterminate | Agreement analysis only |
| `vau_gender` | Sex | 1 female, 2 male | Predictor |
| `vau_slumarea` | Settlement | 1 Korogocho, 2 Viwandani | Predictor |
| `vau_yeardeath` | Year of death | 2002–2016 | Predictor (numeric) |
| `vau_agedeath_years` | Age at death in completed years | numeric | Descriptives (Table 1) |
| `vau_agegroupdeath` | Age group at death | −1 neonate, 0 infant, 1 (1–4), then 5-year bands | Predictor (regrouped) |
| `vau_sx_*` (32 items) | Symptoms reported before death | 1 yes, 2 no, 9 not in universe, 9999995 missing | Predictors |
| `vau_illwith_*` (13 items) | Illness history (was ill with…) | 1 yes, 2 no, 8 don't know, 9 not in universe, 9999995 missing | Predictors; also define the sample |

## Derived variables

| Variable | Definition |
|---|---|
| `cause` | Six-category outcome: Communicable, TB/AIDS, NCD, Neonatal, External, Maternal |
| `cause4` | Four-category robustness outcome: Communicable (incl. TB/AIDS), NCD, Neonatal, Maternal & external |
| `interva` | InterVA top cause mapped to the six categories, or Indeterminate |
| `sex` | Female / Male |
| `settlement` | Korogocho / Viwandani |
| `year` | Year of death (numeric) |
| `age_years` | Age at death in years (codes ≥ 999 set to missing) |
| `age_group` | Neonate (0–28d), Infant (<1y), 1–4, 5–14, 15–24, 25–34, 35–44, 45–54, 55–64, 65+ |
| `sx_<symptom>` | 1 if the symptom was reported as "yes", otherwise 0 |
| `hx_<condition>` | 1 if illness history was reported as "yes", otherwise 0 |

### Symptom indicators (`sx_`)

accident, hivaids, bornpremature, cholera, coma, diffdelivery, cough, diarrhoea, diffbreathing, dysentery, fever, fit, injury, jaundice, kwashiorkor, malaria, malformation, marasmus, measles, meningitis, multiplebirth, pneumonia, rapidbreathing, rash, stiffneck, tetanus, tuberculosis, typhoid, smallatbirth, verythin, vomiting, othersymptom

### Illness-history indicators (`hx_`)

hivaids, cholera, dysentery, diarrhoea, kwashiorkor, malaria, marasmus, measles, pneumonia, tetanus, typhoid, tuberculosis, other

Indicators reported for fewer than 5 deaths in the analytic sample are removed. With the shared data file this removes `sx_multiplebirth`.
