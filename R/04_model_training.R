# =============================================================================
# 04_model_training.R
# 80/20 stratified split, random oversampling, 5-fold stratified CV tuning and
# final fits for: multinomial LR, ridge LR, elastic-net LR and Random Forest.
# Output: outputs/models/*.rds, outputs/tables/cv_results.csv
# =============================================================================
source("R/00_setup.R")
dat <- readRDS(file.path(OUT_DIR, "analytic_data.rds"))

fit_all_models <- function(dat, outcome, label) {
  # ---- design matrix (dummy-coded factors, year numeric) ----
  pred_df <- dat %>% select(sex, settlement, age_group, year, matches("^(sx|hx)_"))
  X <- model.matrix(~ ., data = pred_df)[, -1]
  y <- droplevels(dat[[outcome]])

  # ---- stratified 80/20 split ----
  set.seed(SEED)
  train_idx <- caret::createDataPartition(y, p = 1 - TEST_PROP, list = FALSE)[, 1]
  X_train <- X[train_idx, ]; y_train <- y[train_idx]
  X_test  <- X[-train_idx, ]; y_test  <- y[-train_idx]
  cat(sprintf("[%s] train n = %d, test n = %d\n", label, length(y_train), length(y_test)))

  # ---- oversampling helpers on matrices ----
  os_index <- function(yv, seed) {
    set.seed(seed); n_max <- max(table(yv))
    unlist(lapply(levels(yv), function(k) {
      idx <- which(yv == k)
      c(idx, if (length(idx) < n_max) sample(idx, n_max - length(idx), replace = TRUE))
    }))
  }

  # ---- model fitting/prediction functions ----
  scaler <- function(Xtr) list(center = colMeans(Xtr), scale = pmax(apply(Xtr, 2, sd), 1e-8))
  apply_scale <- function(Xm, s) sweep(sweep(Xm, 2, s$center), 2, s$scale, "/")

  fit_multinom <- function(Xtr, ytr, ...) {
    s <- scaler(Xtr)
    m <- nnet::multinom(y ~ ., data = data.frame(y = ytr, apply_scale(Xtr, s), check.names = TRUE),
                        MaxNWts = 100000, maxit = 1000, trace = FALSE)
    list(type = "multinom", model = m, scale = s)
  }
  fit_glmnet <- function(Xtr, ytr, C, alpha) {
    m <- glmnet::glmnet(Xtr, ytr, family = "multinomial", alpha = alpha,
                        lambda = c_to_lambda(C, nrow(Xtr)), standardize = TRUE)
    list(type = "glmnet", model = m)
  }
  fit_rf <- function(Xtr, ytr, depth) {
    m <- ranger::ranger(x = as.data.frame(Xtr), y = ytr, num.trees = RF_TREES,
                        mtry = floor(sqrt(ncol(Xtr))), max.depth = depth,
                        probability = TRUE, importance = "impurity", seed = SEED)
    list(type = "ranger", model = m)
  }
  predict_prob <- function(fit, Xnew, lv) {
    p <- switch(fit$type,
      multinom = predict(fit$model, newdata = data.frame(apply_scale(Xnew, fit$scale), check.names = TRUE), type = "probs"),
      glmnet   = predict(fit$model, newx = Xnew, type = "response")[, , 1],
      ranger   = predict(fit$model, data = as.data.frame(Xnew))$predictions)
    p <- as.matrix(p)
    if (ncol(p) == 1 && length(lv) == 2) p <- cbind(1 - p, p)
    p[, lv, drop = FALSE]
  }

  # ---- candidate grids ----
  grids <- list(
    multinomial = list(list()),
    ridge       = lapply(RIDGE_C, function(C) list(C = C, alpha = 0)),
    elastic_net = unlist(lapply(ENET_C, function(C) lapply(ENET_L1_RATIO, function(a) list(C = C, alpha = a))), recursive = FALSE),
    random_forest = lapply(RF_DEPTHS, function(d) list(depth = d)))
  fitters <- list(
    multinomial   = function(X, y, p) fit_multinom(X, y),
    ridge         = function(X, y, p) fit_glmnet(X, y, p$C, p$alpha),
    elastic_net   = function(X, y, p) fit_glmnet(X, y, p$C, p$alpha),
    random_forest = function(X, y, p) fit_rf(X, y, p$depth))

  # ---- training data used for CV and final fit ----
  os_tr <- os_index(y_train, SEED)
  if (OVERSAMPLE_IN_CV) { X_cv <- X_train; y_cv <- y_train } else { X_cv <- X_train[os_tr, ]; y_cv <- y_train[os_tr] }
  set.seed(SEED)
  folds <- caret::createFolds(y_cv, k = N_FOLDS, list = TRUE)
  lv <- levels(y)

  cv_rows <- list(); final <- list()
  for (mname in names(grids)) {
    res <- map_dfr(seq_along(grids[[mname]]), function(g) {
      params <- grids[[mname]][[g]]
      accs <- map_dbl(seq_along(folds), function(f) {
        val <- folds[[f]]; tr <- setdiff(seq_along(y_cv), val)
        Xtr <- X_cv[tr, ]; ytr <- y_cv[tr]
        if (OVERSAMPLE_IN_CV) { o <- os_index(ytr, SEED + f); Xtr <- Xtr[o, ]; ytr <- ytr[o] }
        fit <- fitters[[mname]](Xtr, ytr, params)
        pr  <- predict_prob(fit, X_cv[val, , drop = FALSE], lv)
        mean(lv[max.col(pr, ties.method = "first")] == y_cv[val])
      })
      tibble(scheme = label, model = mname, grid_id = g,
             params = paste(names(params), unlist(params), sep = "=", collapse = "; "),
             cv_accuracy = mean(accs), cv_sd = sd(accs))
    })
    best <- res %>% slice_max(cv_accuracy, n = 1, with_ties = FALSE)
    cat(sprintf("[%s] %-13s best %s  CV acc = %.3f\n", label, mname, best$params, best$cv_accuracy))
    cv_rows[[mname]] <- res %>% mutate(selected = grid_id == best$grid_id)
    # final fit on the full oversampled training set
    final[[mname]] <- fitters[[mname]](X_train[os_tr, ], y_train[os_tr], grids[[mname]][[best$grid_id]])
    final[[mname]]$cv_accuracy <- best$cv_accuracy
  }

  list(label = label, X = X, y = y, train_idx = train_idx, X_test = X_test, y_test = y_test,
       models = final, cv = bind_rows(cv_rows), predict_prob = predict_prob, levels = lv)
}

res6 <- fit_all_models(dat, "cause", "6-class")
saveRDS(res6, file.path(MODEL_DIR, "models_6class.rds"))
write_csv(res6$cv, file.path(TAB_DIR, "cv_results_6class.csv"))
