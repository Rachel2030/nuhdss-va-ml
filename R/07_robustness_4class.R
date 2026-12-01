# =============================================================================
# 07_robustness_4class.R  -  Coarse 4-class robustness check (Figure 11)
# =============================================================================
source("R/00_setup.R")
source_lines <- readLines("R/04_model_training.R")
# Re-use fit_all_models() without re-running the 6-class fit
eval(parse(text = source_lines[seq_len(grep("^res6 <-", source_lines) - 1)]))

dat  <- readRDS(file.path(OUT_DIR, "analytic_data.rds"))
res4 <- fit_all_models(dat, "cause4", "4-class")
saveRDS(res4, file.path(MODEL_DIR, "models_4class.rds"))
res6 <- readRDS(file.path(MODEL_DIR, "models_6class.rds"))

score <- function(res, m) {
  prob <- res$predict_prob(res$models[[m]], res$X_test, res$levels)
  pred <- factor(res$levels[max.col(prob, ties.method = "first")], levels = res$levels)
  classification_metrics(res$y_test, pred, prob)$overall %>% mutate(scheme = res$label, model = m, .before = 1)
}
comp <- bind_rows(lapply(c("multinomial", "random_forest"), function(m) bind_rows(score(res6, m), score(res4, m))))
write_csv(comp %>% mutate(across(where(is.numeric), ~ round(.x, 3))), file.path(TAB_DIR, "robustness_6v4class.csv"))
print(comp, width = Inf)

f11 <- comp %>% select(scheme, model, Accuracy = accuracy, Kappa = kappa, `Balanced accuracy` = balanced_accuracy, `F1 (macro)` = f1_macro) %>%
  pivot_longer(-c(scheme, model)) %>%
  mutate(model = recode(model, multinomial = "Multinomial LR", random_forest = "Random Forest"),
         scheme = factor(scheme, levels = c("6-class", "4-class"))) %>%
  ggplot(aes(x = name, y = value, fill = scheme)) +
  geom_col(position = position_dodge(0.8), width = 0.7) +
  geom_text(aes(label = sprintf("%.2f", value)), position = position_dodge(0.8), vjust = -0.3, size = 2.7) +
  facet_wrap(~ model) + scale_fill_manual(values = c(`6-class` = "#4e79a7", `4-class` = "#f28e2b")) +
  scale_y_continuous(limits = c(0, 1.05)) +
  labs(x = NULL, y = NULL, fill = "Scheme", title = "Primary 6-class vs coarse 4-class robustness scheme") +
  theme(legend.position = "top")
save_plot(f11, "fig11_robustness_4class", w = 10)
