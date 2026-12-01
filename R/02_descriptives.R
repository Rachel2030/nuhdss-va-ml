# =============================================================================
# 02_descriptives.R  -  Table 1 and Figures 1-4
# =============================================================================
source("R/00_setup.R")
dat <- readRDS(file.path(OUT_DIR, "analytic_data.rds"))

# ---- Table 1 ------------------------------------------------------------------
tab1 <- dat %>%
  group_by(cause) %>%
  summarise(n = n(),
            median_age = median(age_years, na.rm = TRUE),
            q1 = quantile(age_years, .25, na.rm = TRUE),
            q3 = quantile(age_years, .75, na.rm = TRUE),
            female_pct = 100 * mean(sex == "Female"),
            korogocho_pct = 100 * mean(settlement == "Korogocho"), .groups = "drop") %>%
  mutate(pct = 100 * n / sum(n),
         `N (%)` = sprintf("%s (%.1f%%)", comma(n), pct),
         `Median age, yrs (IQR)` = sprintf("%g (%g-%g)", median_age, q1, q3),
         `Female, %` = round(female_pct, 1), `Korogocho, %` = round(korogocho_pct, 1)) %>%
  select(Category = cause, `N (%)`, `Median age, yrs (IQR)`, `Female, %`, `Korogocho, %`)
write_csv(tab1, file.path(TAB_DIR, "table1_sample_characteristics.csv"))
print(tab1)

# ---- Figure 1: cause distribution ---------------------------------------------
f1 <- dat %>% count(cause) %>% mutate(pct = n / sum(n)) %>%
  ggplot(aes(x = fct_rev(cause), y = n)) +
  geom_col(fill = "#2a78d6", width = 0.7) +
  geom_text(aes(label = sprintf("%s (%.1f%%)", comma(n), 100 * pct)), hjust = -0.1, size = 3.5) +
  coord_flip() + scale_y_continuous(expand = expansion(mult = c(0, .2))) +
  labs(x = NULL, y = "Number of deaths",
       title = sprintf("Physician-assigned cause of death, openVA-aligned 6-class scheme (N = %s)", comma(nrow(dat))))
save_plot(f1, "fig1_cause_distribution")

# ---- Figure 2: age-group composition -------------------------------------------
f2 <- dat %>% count(cause, age_group) %>% group_by(cause) %>% mutate(pct = n / sum(n)) %>%
  ggplot(aes(x = cause, y = pct, fill = age_group)) +
  geom_col(width = 0.7) + scale_y_continuous(labels = percent) +
  scale_fill_viridis_d(option = "C", end = 0.9) +
  labs(x = NULL, y = "Share of deaths", fill = "Age group",
       title = "Age-group composition within each cause-of-death category")
save_plot(f2, "fig2_age_by_cause", w = 9)

# ---- Figure 3: symptom / illness-history prevalence ----------------------------
bin_vars <- grep("^(sx|hx)_", names(dat), value = TRUE)
f3 <- dat %>% select(cause, all_of(bin_vars)) %>%
  pivot_longer(-cause, names_to = "indicator") %>%
  group_by(cause, indicator) %>% summarise(pct = 100 * mean(value), .groups = "drop") %>%
  ggplot(aes(x = cause, y = indicator, fill = pct)) +
  geom_tile(colour = "white") + geom_text(aes(label = round(pct)), size = 2.6) +
  scale_fill_gradient(low = "#f7fbff", high = "#08306b", name = "%") +
  labs(x = NULL, y = NULL, title = "Reported symptom (sx_) and illness-history (hx_) prevalence by cause")
save_plot(f3, "fig3_symptom_prevalence", w = 8, h = 10)

# ---- Figure 4: sex and settlement ----------------------------------------------
f4 <- dat %>% select(cause, Sex = sex, Settlement = settlement) %>%
  pivot_longer(-cause, names_to = "dimension", values_to = "group") %>%
  count(cause, dimension, group) %>% group_by(cause, dimension) %>% mutate(pct = n / sum(n)) %>%
  ggplot(aes(x = cause, y = pct, fill = group)) + geom_col(width = 0.7) +
  facet_wrap(~ dimension) + scale_y_continuous(labels = percent) +
  scale_fill_manual(values = c(Female = "#e15759", Male = "#4e79a7", Korogocho = "#f28e2b", Viwandani = "#59a14f")) +
  labs(x = NULL, y = "Share of deaths", fill = NULL, title = "Sex and settlement composition by cause") +
  theme(axis.text.x = element_text(angle = 30, hjust = 1))
save_plot(f4, "fig4_sex_settlement", w = 10)
