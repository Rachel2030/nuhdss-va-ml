# =============================================================================
# 00_setup.R  -  Packages, paths, global settings and helper functions
# Machine learning for verbal-autopsy cause-of-death classification (NUHDSS)
# =============================================================================

suppressPackageStartupMessages({
  library(haven)      # read Stata .dta
  library(dplyr)
  library(tidyr)
  library(forcats)
  library(readr)
  library(purrr)
  library(ggplot2)
  library(scales)
  library(nnet)       # multinomial logistic regression
  library(glmnet)     # ridge / elastic-net multinomial regression
  library(ranger)     # Random Forest (supports max.depth and Gini importance)
  library(caret)      # stratified splits/folds, correlation filter
  library(pROC)       # one-vs-rest ROC-AUC
})

# ---- Paths ------------------------------------------------------------------
DATA_FILE  <- file.path("data", "Verbalautopsy_2002-2015_NUHDSS.dta")
OUT_DIR    <- "outputs"
FIG_DIR    <- file.path(OUT_DIR, "figures")
TAB_DIR    <- file.path(OUT_DIR, "tables")
MODEL_DIR  <- file.path(OUT_DIR, "models")
for (d in c(OUT_DIR, FIG_DIR, TAB_DIR, MODEL_DIR)) dir.create(d, showWarnings = FALSE, recursive = TRUE)

# ---- Global settings (see docs/methods.md) -------------------------------------
SEED              <- 2025      # single seed used for split, folds, oversampling, RF
TEST_PROP         <- 0.20      # 80/20 stratified train/test split
N_FOLDS           <- 5         # stratified k-fold CV for tuning
MIN_POSITIVES     <- 5         # drop binary predictors reported for fewer than 5 deaths
CORR_CUTOFF       <- 0.90      # drop one of any predictor pair with |r| > 0.90
RF_TREES          <- 300
RF_DEPTHS         <- c(8, 12, 0)                 # 0 = unrestricted (ranger)
RIDGE_C           <- c(0.01, 0.1, 1, 10)         # inverse regularisation strength
ENET_C            <- c(0.1, 1, 10)
ENET_L1_RATIO     <- c(0.2, 0.5, 0.8)
# The manuscript describes oversampling the training set and tuning by CV on it.
# FALSE reproduces that description; TRUE oversamples inside each CV training fold,
# which avoids optimistic CV estimates (recommended for future work).
OVERSAMPLE_IN_CV  <- FALSE

CLASSES_6 <- c("Communicable", "TB/AIDS", "NCD", "Neonatal", "External", "Maternal")
CLASSES_4 <- c("Communicable (incl. TB/AIDS)", "NCD", "Neonatal", "Maternal & external")

theme_set(theme_minimal(base_size = 11) +
            theme(panel.grid.minor = element_blank(), plot.title.position = "plot"))

# ---- Helper functions ---------------------------------------------------------

# Random oversampling with replacement of every class up to the size of the largest class
oversample <- function(df, outcome = "cause", seed = SEED) {
  set.seed(seed)
  n_max <- max(table(df[[outcome]]))
  df %>%
    group_by(.data[[outcome]]) %>%
    group_modify(~ if (nrow(.x) < n_max)
      bind_rows(.x, slice_sample(.x, n = n_max - nrow(.x), replace = TRUE)) else .x) %>%
    ungroup()
}

# sklearn LogisticRegression(C) <-> glmnet(lambda): lambda = 1 / (C * n)
c_to_lambda <- function(C, n) 1 / (C * n)

# Classification metrics used in the manuscript
classification_metrics <- function(truth, pred, prob) {
  lv    <- levels(truth)
  pred  <- factor(pred, levels = lv)
  cm    <- table(truth = truth, pred = pred)
  n     <- sum(cm)
  tp    <- diag(cm)
  fp    <- colSums(cm) - tp
  fn    <- rowSums(cm) - tp
  tn    <- n - tp - fp - fn
  precision   <- ifelse(tp + fp == 0, 0, tp / (tp + fp))      # sklearn zero_division = 0
  recall      <- ifelse(tp + fn == 0, 0, tp / (tp + fn))
  f1          <- ifelse(precision + recall == 0, 0, 2 * precision * recall / (precision + recall))
  specificity <- tn / (tn + fp)
  po <- sum(tp) / n
  pe <- sum(rowSums(cm) * colSums(cm)) / n^2
  auc <- sapply(lv, function(k) {
    y <- as.integer(truth == k)
    if (length(unique(y)) < 2) return(NA_real_)
    as.numeric(pROC::auc(pROC::roc(y, prob[, k], quiet = TRUE, direction = "<")))
  })
  p_true <- prob[cbind(seq_len(n), match(as.character(truth), colnames(prob)))]
  list(
    overall = tibble(
      accuracy          = po,
      kappa             = (po - pe) / (1 - pe),
      precision_macro   = mean(precision),
      recall_macro      = mean(recall),
      f1_macro          = mean(f1),
      specificity_macro = mean(specificity),
      balanced_accuracy = (mean(recall) + mean(specificity)) / 2,  # as defined in the manuscript
      roc_auc_ovr_macro = mean(auc, na.rm = TRUE),
      log_loss          = -mean(log(pmin(pmax(p_true, 1e-15), 1 - 1e-15)))
    ),
    by_class = tibble(class = lv, n = as.integer(rowSums(cm)), precision, recall, f1, specificity, auc),
    confusion = cm
  )
}

save_plot <- function(p, name, w = 8, h = 5) {
  ggsave(file.path(FIG_DIR, paste0(name, ".png")), p, width = w, height = h, dpi = 300, bg = "white")
}
