# Installs the R packages used by this repository (R >= 4.2 recommended)
pkgs <- c("haven", "dplyr", "tidyr", "forcats", "readr", "purrr", "tibble", "ggplot2", "scales",
          "nnet", "glmnet", "ranger", "caret", "pROC")
missing <- setdiff(pkgs, rownames(installed.packages()))
if (length(missing)) install.packages(missing, repos = "https://cloud.r-project.org")
invisible(lapply(pkgs, library, character.only = TRUE))
message("All packages installed.")
