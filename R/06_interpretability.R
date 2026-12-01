# =============================================================================
# 06_interpretability.R  -  RF Gini importance (Fig 9) and standardised
# multinomial coefficients (Fig 10)
# =============================================================================
source("R/00_setup.R")
res <- readRDS(file.path(MODEL_DIR, "models_6class.rds"))

# ---- Figure 9: Random Forest Gini importance ----------------------------------
imp <- tibble(variable = names(res$models$random_forest$model$variable.importance),
              importance = res$models$random_forest$model$variable.importance) %>%
  arrange(desc(importance))
write_csv(imp, file.path(TAB_DIR, "rf_variable_importance.csv"))
f9 <- imp %>% slice_head(n = 15) %>%
  ggplot(aes(x = reorder(variable, importance), y = importance)) +
  geom_col(fill = "#e15759", width = 0.7) + coord_flip() +
  labs(x = NULL, y = "Mean decrease in Gini impurity", title = "Top 15 predictors, Random Forest (Gini importance)")
save_plot(f9, "fig9_rf_importance", w = 7, h = 5.5)

# ---- Figure 10: standardised multinomial coefficients -----------------------------
# nnet::multinom uses the first class (Communicable) as reference; coefficients for
# the other classes are log-odds relative to Communicable on standardised predictors.
co <- coef(res$models$multinomial$model)
coef_df <- as.data.frame(co) %>% tibble::rownames_to_column("class") %>%
  pivot_longer(-class, names_to = "variable", values_to = "coef") %>%
  filter(variable != "(Intercept)")
write_csv(coef_df, file.path(TAB_DIR, "multinomial_standardised_coefficients.csv"))
f10 <- coef_df %>% group_by(class) %>% slice_max(abs(coef), n = 7) %>% ungroup() %>%
  mutate(variable = paste(variable, class, sep = "___")) %>%
  ggplot(aes(x = reorder(variable, coef), y = coef, fill = coef > 0)) +
  geom_col(width = 0.7) + coord_flip() + facet_wrap(~ class, scales = "free_y") +
  scale_x_discrete(labels = function(x) sub("___.*$", "", x)) +
  scale_fill_manual(values = c(`TRUE` = "#4e79a7", `FALSE` = "#e15759"), guide = "none") +
  labs(x = NULL, y = "Standardised coefficient (log-odds vs Communicable)",
       title = "Top 7 predictors by standardised coefficient, per class (multinomial LR)")
save_plot(f10, "fig10_multinomial_coefficients", w = 11, h = 7)
