# =============================================================================
# run_all.R  -  Runs the full pipeline end to end
# Usage (from the repository root):  Rscript run_all.R
# =============================================================================
steps <- c("R/01_data_preparation.R", "R/02_descriptives.R", "R/03_interva_agreement.R",
           "R/04_model_training.R", "R/05_evaluation.R", "R/06_interpretability.R",
           "R/07_robustness_4class.R")
for (s in steps) {
  message("\n==== Running ", s, " ====")
  source(s, echo = FALSE, local = new.env())
}
writeLines(capture.output(sessionInfo()), "outputs/sessionInfo.txt")
message("\nDone. Results are in outputs/tables and outputs/figures.")
