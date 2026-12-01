# =============================================================================
# 01_data_preparation.R
# Reads the NUHDSS VA file, defines the analytic sample, maps physician causes to
# the openVA-aligned 6-class (and 4-class robustness) scheme, builds predictors.
# Output: outputs/analytic_data.rds
# =============================================================================
source("R/00_setup.R")

raw <- haven::read_dta(DATA_FILE)
cat("Records in source file:", nrow(raw), "\n")

# ---- 1. Records with a completed VA and the illness-history module ----------
# The manuscript sample (N = 3,347 labelled records) corresponds to VA records in
# which every illness-history item (vau_illwith_*) was answered yes or no.
illwith_vars <- grep("^vau_illwith_", names(raw), value = TRUE)
sx_vars      <- grep("^vau_sx_", names(raw), value = TRUE)

va <- raw %>%
  mutate(across(everything(), ~ haven::zap_labels(.x))) %>%
  filter(!pcodbroad_immed_final %in% c(995, 9999995)) %>%                 # VA not done / missing
  filter(if_all(all_of(illwith_vars), ~ .x %in% c(1, 2)))                # illness-history module completed
cat("Labelled VA records (illness-history module complete):", nrow(va), "\n")
cat("  physician indeterminate (991):", sum(va$pcodbroad_immed_final == 991), "\n")
cat("  physician COD not yet assigned (994):", sum(va$pcodbroad_immed_final == 994), "\n")

# ---- 2. Exclude deaths without a definitive physician cause ------------------
va <- va %>% filter(!pcodbroad_immed_final %in% c(991, 994))
cat("Analytic sample (definitive physician cause):", nrow(va), "\n")

# ---- 3. Map the 18 physician broad-cause codes to the openVA/GBD 6-class scheme
map_6class <- function(code) {
  dplyr::case_when(
    code %in% c(9, 17, 14, 961, 13)          ~ "Communicable", # infectious, RTI, meningitis, other communicable, malnutrition
    code %in% c(1, 18)                       ~ "TB/AIDS",      # AIDS/HIV, tuberculosis
    code %in% c(4, 16, 2, 11, 6, 3, 5, 962)  ~ "NCD",          # CVD, malignancies, anaemia, liver, diabetes, asthma, COPD, other NCD
    code == 15                               ~ "Neonatal",
    code == 10                               ~ "External",     # injuries
    code == 8                                ~ "Maternal",     # direct obstetric
    TRUE ~ NA_character_)
}
# InterVA broad codes include three extra groups: 7 diarrhoeal, 12 malaria (communicable), 963 other external
map_interva <- function(code) {
  dplyr::case_when(
    code %in% c(7, 12)  ~ "Communicable",
    code == 963         ~ "External",
    code == 992         ~ "Indeterminate",
    TRUE                ~ map_6class(code))
}

va <- va %>%
  mutate(
    cause   = factor(map_6class(pcodbroad_immed_final), levels = CLASSES_6),
    cause4  = factor(case_when(
      cause %in% c("Communicable", "TB/AIDS") ~ "Communicable (incl. TB/AIDS)",
      cause %in% c("External", "Maternal")    ~ "Maternal & external",
      TRUE ~ as.character(cause)), levels = CLASSES_4),
    interva = factor(map_interva(icodbroad_1), levels = c(CLASSES_6, "Indeterminate"))
  )
stopifnot(!any(is.na(va$cause)))
print(table(va$cause))

# ---- 4. Demographic predictors ----------------------------------------------
va <- va %>%
  mutate(
    sex        = factor(if_else(vau_gender == 1, "Female", "Male")),
    settlement = factor(case_when(vau_slumarea == 1 ~ "Korogocho", vau_slumarea == 2 ~ "Viwandani")),
    year       = as.numeric(vau_yeardeath),
    age_years  = if_else(vau_agedeath_years >= 999, NA_real_, as.numeric(vau_agedeath_years)),
    age_group  = factor(case_when(
      vau_agegroupdeath == -1             ~ "Neonate (0-28d)",
      vau_agegroupdeath == 0              ~ "Infant (<1y)",
      vau_agegroupdeath == 1              ~ "1-4",
      vau_agegroupdeath %in% c(5, 10)     ~ "5-14",
      vau_agegroupdeath %in% c(15, 20)    ~ "15-24",
      vau_agegroupdeath %in% c(25, 30)    ~ "25-34",
      vau_agegroupdeath %in% c(35, 40)    ~ "35-44",
      vau_agegroupdeath %in% c(45, 50)    ~ "45-54",
      vau_agegroupdeath %in% c(55, 60)    ~ "55-64",
      vau_agegroupdeath >= 65             ~ "65+"),
      levels = c("Neonate (0-28d)", "Infant (<1y)", "1-4", "5-14", "15-24", "25-34",
                 "35-44", "45-54", "55-64", "65+"))
  ) %>%
  filter(!is.na(sex), !is.na(settlement), !is.na(age_group), year < 9999995)

# ---- 5. Symptom and illness-history indicators (1 = yes, 0 = otherwise) -----
binary <- va %>%
  transmute(across(all_of(c(sx_vars, illwith_vars)), ~ as.integer(!is.na(.x) & .x == 1)))
names(binary) <- names(binary) %>%
  sub("^vau_sx_", "sx_", .) %>% sub("^vau_illwith_", "hx_", .)

# Drop rare indicators
n_pos <- colSums(binary)
rare  <- names(n_pos)[n_pos < MIN_POSITIVES]
cat("Dropped as rare (< ", MIN_POSITIVES, " deaths):", paste(rare, collapse = ", "), "\n")
binary <- binary[, setdiff(names(binary), rare), drop = FALSE]

# Drop one of each highly correlated pair
high_cor <- caret::findCorrelation(cor(binary), cutoff = CORR_CUTOFF, names = TRUE)
cat("Dropped as highly correlated (|r| >", CORR_CUTOFF, "):", paste(high_cor, collapse = ", "), "\n")
binary <- binary[, setdiff(names(binary), high_cor), drop = FALSE]

analytic <- bind_cols(
  va %>% select(cause, cause4, interva, pcodbroad_immed_final, icodbroad_1,
                sex, settlement, year, age_years, age_group),
  binary)

write_csv(tibble(variable = c(rare, high_cor),
                 reason = c(rep("rare", length(rare)), rep("highly correlated", length(high_cor)))),
          file.path(TAB_DIR, "dropped_predictors.csv"))
saveRDS(analytic, file.path(OUT_DIR, "analytic_data.rds"))
cat("Saved", nrow(analytic), "records and", ncol(binary), "binary predictors.\n")
