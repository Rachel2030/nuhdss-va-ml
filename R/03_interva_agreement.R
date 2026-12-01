# =============================================================================
# 03_interva_agreement.R  -  InterVA top cause vs physician consensus (Figure 5)
# =============================================================================
source("R/00_setup.R")
dat <- readRDS(file.path(OUT_DIR, "analytic_data.rds"))

n_total <- nrow(dat)
n_indet <- sum(dat$interva == "Indeterminate")
classifiable <- dat %>% filter(interva != "Indeterminate") %>%
  mutate(interva = factor(interva, levels = CLASSES_6))
agreement <- mean(classifiable$interva == classifiable$cause)

summary_tbl <- tibble(
  physician_definitive_deaths = n_total,
  interva_indeterminate_n     = n_indet,
  interva_indeterminate_pct   = round(100 * n_indet / n_total, 1),
  both_classifiable_n         = nrow(classifiable),
  agreement_pct               = round(100 * agreement, 1),
  cohen_kappa                 = round(classification_metrics(
    classifiable$cause, classifiable$interva,
    model.matrix(~ interva - 1, classifiable) %>% `colnames<-`(CLASSES_6))$overall$kappa, 3))
write_csv(summary_tbl, file.path(TAB_DIR, "interva_agreement_summary.csv"))
print(summary_tbl)

xt <- classifiable %>% count(cause, interva, .drop = FALSE) %>%
  group_by(cause) %>% mutate(row_pct = 100 * n / sum(n)) %>% ungroup()
write_csv(xt, file.path(TAB_DIR, "interva_vs_physician_crosstab.csv"))

f5 <- ggplot(xt, aes(x = interva, y = fct_rev(cause), fill = row_pct)) +
  geom_tile(colour = "white") + geom_text(aes(label = sprintf("%.0f", row_pct)), size = 3.2) +
  scale_fill_gradient(low = "#f7fbff", high = "#08306b", name = "Row %", limits = c(0, 100)) +
  labs(x = "InterVA top cause (icodbroad_1)", y = "Physician consensus",
       title = sprintf("Agreement between InterVA and physician consensus (%.1f%% overall)", 100 * agreement)) +
  theme(axis.text.x = element_text(angle = 30, hjust = 1))
save_plot(f5, "fig5_interva_agreement", w = 8, h = 5.5)
