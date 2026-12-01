# =============================================================================
# 05_evaluation.R  -  Held-out test performance (Figures 6-8)
# =============================================================================
source("R/00_setup.R")
res <- readRDS(file.path(MODEL_DIR, "models_6class.rds"))

model_names <- c(multinomial = "Multinomial LR", ridge = "Ridge LR",
                 elastic_net = "Elastic-net LR", random_forest = "Random Forest")

evals <- imap(res$models, function(fit, m) {
  prob <- res$predict_prob(fit, res$X_test, res$levels)
  pred <- factor(res$levels[max.col(prob, ties.method = "first")], levels = res$levels)
  out  <- classification_metrics(res$y_test, pred, prob)
  out$overall  <- out$overall %>% mutate(model = model_names[m], cv_accuracy = fit$cv_accuracy, .before = 1)
  out$by_class <- out$by_class %>% mutate(model = model_names[m], .before = 1)
  out
})

overall  <- map_dfr(evals, "overall")
by_class <- map_dfr(evals, "by_class")
write_csv(overall %>% mutate(across(where(is.numeric), ~ round(.x, 3))), file.path(TAB_DIR, "test_performance_6class.csv"))
write_csv(by_class %>% mutate(across(where(is.numeric), ~ round(.x, 3))), file.path(TAB_DIR, "class_performance_6class.csv"))
print(overall, width = Inf)

# ---- Figure 6: performance across models --------------------------------------
f6 <- overall %>%
  select(model, Accuracy = accuracy, Kappa = kappa, `F1 (macro)` = f1_macro,
         `Sensitivity (macro)` = recall_macro, `Specificity (macro)` = specificity_macro,
         `Balanced accuracy` = balanced_accuracy, `ROC-AUC (OvR)` = roc_auc_ovr_macro) %>%
  pivot_longer(-model, names_to = "metric") %>%
  ggplot(aes(x = metric, y = value, fill = model)) +
  geom_col(position = position_dodge(0.8), width = 0.75) +
  geom_text(aes(label = sprintf("%.2f", value)), position = position_dodge(0.8), vjust = -0.3, size = 2.5) +
  scale_fill_manual(values = c("#4e79a7", "#76b7b2", "#59a14f", "#e15759")) +
  scale_y_continuous(limits = c(0, 1.05)) +
  labs(x = NULL, y = NULL, fill = NULL,
       title = sprintf("Held-out test performance (6-class, natural class distribution, n = %d)", length(res$y_test))) +
  theme(axis.text.x = element_text(angle = 20, hjust = 1), legend.position = "top")
save_plot(f6, "fig6_test_performance", w = 10)

# ---- Figure 7: log loss and CV-to-test gap --------------------------------------
f7 <- overall %>% select(model, `Log loss` = log_loss, `CV accuracy` = cv_accuracy, `Test accuracy` = accuracy) %>%
  pivot_longer(-model) %>%
  mutate(panel = if_else(name == "Log loss", "Probability calibration (log loss, lower is better)",
                         "Cross-validation vs held-out test accuracy")) %>%
  ggplot(aes(x = model, y = value, fill = name)) +
  geom_col(position = position_dodge(0.8), width = 0.7) +
  geom_text(aes(label = sprintf("%.3f", value)), position = position_dodge(0.8), vjust = -0.3, size = 2.7) +
  facet_wrap(~ panel, scales = "free_y") +
  scale_fill_manual(values = c(`Log loss` = "#9c755f", `CV accuracy` = "#bab0ac", `Test accuracy` = "#4e79a7")) +
  labs(x = NULL, y = NULL, fill = NULL) + theme(legend.position = "top", axis.text.x = element_text(angle = 20, hjust = 1))
save_plot(f7, "fig7_logloss_cv_gap", w = 11)

# ---- Figure 8: row-normalised confusion matrices ---------------------------------
cm_df <- imap_dfr(evals, function(e, m) as.data.frame(e$confusion) %>% mutate(model = model_names[m])) %>%
  group_by(model, truth) %>% mutate(row_pct = ifelse(sum(Freq) == 0, 0, Freq / sum(Freq))) %>% ungroup()
write_csv(cm_df, file.path(TAB_DIR, "confusion_matrices_6class.csv"))
f8 <- ggplot(cm_df, aes(x = pred, y = fct_rev(truth), fill = row_pct)) +
  geom_tile(colour = "white") + geom_text(aes(label = sprintf("%.2f", row_pct)), size = 2.6) +
  facet_wrap(~ model) + scale_fill_gradient(low = "#f7fbff", high = "#08306b", limits = c(0, 1), name = "Row\nproportion") +
  labs(x = "Predicted", y = "Physician consensus", title = "Confusion matrices on the held-out test set (row-normalised)") +
  theme(axis.text.x = element_text(angle = 30, hjust = 1))
save_plot(f8, "fig8_confusion_matrices", w = 11, h = 8)
