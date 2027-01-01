# SPDX-License-Identifier: MIT
# Native R 4.5.1 counterfactual quantile & distribution-regression estimator
# for Chernozhukov, Fernandez-Val & Melly (2013, Econometrica) on bundled CPS
# 1979 (`un79rw.dta`, N=38,394) and 1988 (`cps88.dta`, N=144,750) microdata.

suppressPackageStartupMessages({
  library(haven)
  library(quantreg)
})

args <- commandArgs(trailingOnly = TRUE)
base_dir <- if (length(args) >= 1) args[1] else "C:/projects/gender-pay-gap/replications/chernozhukov_fernandez_val_melly_2013"
data_dir <- file.path(base_dir, "upstream", "extracted", "Data")
out_json <- file.path(base_dir, "harness", "r_cfvm_results.json")

prep_wave <- function(df, year_val) {
  d <- as.data.frame(df)
  if (year_val == 1988) {
    d$wage <- d$wage * 0.631
  }
  d$logw <- log(d$wage)
  d$ew <- d$eweight / mean(d$eweight)
  d$grade1to4 <- as.numeric(d$educ <= 4)
  d$grade5to6 <- as.numeric(d$educ <= 6)
  d$grade7to8 <- as.numeric(d$educ <= 8)
  d$grade9 <- as.numeric(d$educ <= 9)
  d$grade10 <- as.numeric(d$educ <= 10)
  d$grade11 <- as.numeric(d$educ <= 11)
  d$highschool <- as.numeric(d$educ <= 12)
  d$somecollege <- as.numeric(d$educ <= 15)
  d$college <- as.numeric(d$educ <= 16)
  ex10 <- d$exper / 10.0
  d$exper <- ex10
  d$egrade1to4 <- ex10 * d$grade1to4
  d$egrade5to6 <- ex10 * d$grade5to6
  d$egrade7to8 <- ex10 * d$grade7to8
  d$egrade9 <- ex10 * d$grade9
  d$egrade10 <- ex10 * d$grade10
  d$egrade11 <- ex10 * d$grade11
  d$ehighschool <- ex10 * d$highschool
  d$esomecollege <- ex10 * d$somecollege
  d$ecollege <- ex10 * d$college
  d$exper2 <- ex10^2
  d$exper3 <- ex10^3
  d$exper4 <- ex10^4

  # Occupation & industry dummies matching `Codes/data preparation.do`
  occ_vals <- sort(unique(d$nocc))
  for (idx in seq_along(occ_vals)) {
    if (idx >= 2) {
      d[[paste0("oc", idx)]] <- as.numeric(d$nocc == occ_vals[idx])
    }
  }
  ind_vals <- sort(unique(d$nind))
  for (idx in seq_along(ind_vals)) {
    if (idx >= 2) {
      d[[paste0("ind", idx)]] <- as.numeric(d$nind == ind_vals[idx])
    }
  }
  d
}

wquant <- function(y, w, probs) {
  ord <- order(y)
  ys <- y[ord]
  ws <- w[ord]
  cdf <- cumsum(ws) / sum(ws)
  approx(cdf, ys, xout = probs, rule = 2, ties = "ordered")$y
}

full_rank_cols <- function(X) {
  q <- qr(X, tol = 1e-6)
  sort(q$pivot[seq_len(q$rank)])
}

safe_rq_coef <- function(X_full, y_vec, tau_val, w_vec) {
  cols <- full_rank_cols(X_full * sqrt(pmax(w_vec, 1e-8)))
  Xr <- X_full[, cols, drop = FALSE]
  b_sub <- tryCatch(
    rq.wfit(Xr, y_vec, tau = tau_val, weights = w_vec, method = "pfn")$coefficients,
    error = function(e) rq.wfit(Xr, y_vec, tau = tau_val, weights = w_vec, method = "br")$coefficients
  )
  b_sub[is.na(b_sub)] <- 0.0
  b_full <- numeric(ncol(X_full))
  b_full[cols] <- b_sub
  b_full
}

# CFVM quantile-regression counterfactual distribution estimator:
# Fits weighted QR on grid u_grid in (0, 1) separately for Women (F) and Men (M),
# integrates predicted conditional quantiles X_M %*% beta_F(u) weighted by w_M
# to form the counterfactual marginal quantile function Q_tau(Y<F|M>), and computes
# exchangeable multiplier-bootstrap SEs.
estimate_cfvm_gender_qr <- function(d, x_cols, taus_eval = c(0.10, 0.25, 0.50, 0.75, 0.90), n_u = 19, n_boot = 20, seed = 2013) {
  set.seed(seed)
  men <- d[d$female == 0, ]
  wom <- d[d$female == 1, ]

  ym <- men$logw; wm <- men$ew
  yf <- wom$logw; wf <- wom$ew

  # Keep columns with positive variance in both groups
  keep_cols <- c()
  for (cn in x_cols) {
    if ((cn %in% names(d)) && sd(men[[cn]]) > 1e-4 && sd(wom[[cn]]) > 1e-4) {
      keep_cols <- c(keep_cols, cn)
    }
  }
  Xm_raw <- cbind(1.0, as.matrix(men[, keep_cols, drop = FALSE]))
  Xf_raw <- cbind(1.0, as.matrix(wom[, keep_cols, drop = FALSE]))
  joint_cols <- intersect(full_rank_cols(Xm_raw), full_rank_cols(Xf_raw))
  Xm <- Xm_raw[, joint_cols, drop = FALSE]
  Xf <- Xf_raw[, joint_cols, drop = FALSE]

  u_grid <- seq(1 / (n_u + 1), n_u / (n_u + 1), length.out = n_u)

  fit_once <- function(Xm_u, ym_u, wm_use, Xf_u, yf_u, wf_use) {
    # Observed quantiles
    qm_obs <- wquant(ym_u, wm_use, taus_eval)
    qf_obs <- wquant(yf_u, wf_use, taus_eval)
    raw_gap <- qf_obs - qm_obs

    # Conditional quantile processes
    Bm <- matrix(0, nrow = ncol(Xm_u), ncol = n_u)
    Bf <- matrix(0, nrow = ncol(Xf_u), ncol = n_u)
    for (k in seq_along(u_grid)) {
      u <- u_grid[k]
      Bm[, k] <- safe_rq_coef(Xm_u, ym_u, u, wm_use)
      Bf[, k] <- safe_rq_coef(Xf_u, yf_u, u, wf_use)
    }

    # Counterfactual Y<F|M>: female wage structure applied to male covariate distribution
    pred_f_on_m <- as.vector(Xm_u %*% Bf)
    w_rep_m <- rep(wm_use, times = n_u)
    q_f_given_m <- wquant(pred_f_on_m, w_rep_m, taus_eval)

    # Fitted Y<M|M> and Y<F|F> via QR process for internal consistency
    pred_m_on_m <- as.vector(Xm_u %*% Bm)
    q_m_given_m <- wquant(pred_m_on_m, w_rep_m, taus_eval)

    pred_m_on_f <- as.vector(Xf_u %*% Bm)
    w_rep_f <- rep(wf_use, times = n_u)
    q_m_given_f <- wquant(pred_m_on_f, w_rep_f, taus_eval)

    pred_f_on_f <- as.vector(Xf_u %*% Bf)
    q_f_given_f <- wquant(pred_f_on_f, w_rep_f, taus_eval)

    # Structure (unexplained) gap under male X reference: Q(Y<F|M>) - Q(Y<M|M>)
    struct_male_x <- q_f_given_m - q_m_given_m
    # Composition (explained) gap under female structure: Q(Y<F|F>) - Q(Y<F|M>)
    comp_fem_b <- q_f_given_f - q_f_given_m
    # Structure (unexplained) gap under female X reference: Q(Y<F|F>) - Q(Y<M|F>)
    struct_fem_x <- q_f_given_f - q_m_given_f

    list(
      raw_gap = raw_gap,
      struct_male_x = struct_male_x,
      struct_fem_x = struct_fem_x,
      comp_fem_b = comp_fem_b,
      qm_obs = qm_obs,
      qf_obs = qf_obs
    )
  }

  pt <- fit_once(Xm, ym, wm, Xf, yf, wf)

  boot_raw <- matrix(0, nrow = n_boot, ncol = length(taus_eval))
  boot_sm <- matrix(0, nrow = n_boot, ncol = length(taus_eval))
  boot_sf <- matrix(0, nrow = n_boot, ncol = length(taus_eval))

  # Subsampled / exchangeable exponential multiplier bootstrap (CFVM 2013 Section 4)
  n_m <- nrow(Xm); n_f <- nrow(Xf)
  sub_m <- if (n_m > 4000) sample.int(n_m, 4000) else seq_len(n_m)
  sub_f <- if (n_f > 4000) sample.int(n_f, 4000) else seq_len(n_f)
  scale_m <- sqrt(length(sub_m) / n_m)
  scale_f <- sqrt(length(sub_f) / n_f)
  scale_avg <- 0.5 * (scale_m + scale_f)

  Xm_b <- Xm[sub_m, , drop = FALSE]; ym_b <- ym[sub_m]; wm_b0 <- wm[sub_m]
  Xf_b <- Xf[sub_f, , drop = FALSE]; yf_b <- yf[sub_f]; wf_b0 <- wf[sub_f]

  for (b in seq_len(n_boot)) {
    em <- rexp(length(sub_m), rate = 1.0)
    ef <- rexp(length(sub_f), rate = 1.0)
    wmb <- wm_b0 * em
    wfb <- wf_b0 * ef
    rb <- fit_once(Xm_b, ym_b, wmb, Xf_b, yf_b, wfb)
    boot_raw[b, ] <- rb$raw_gap
    boot_sm[b, ] <- rb$struct_male_x
    boot_sf[b, ] <- rb$struct_fem_x
  }

  se_raw <- apply(boot_raw, 2, sd) * scale_avg
  se_sm <- apply(boot_sm, 2, sd) * scale_avg
  se_sf <- apply(boot_sf, 2, sd) * scale_avg

  # Uniform Kolmogorov-Smirnov sup-t critical value across quantiles (CFVM Theorem 4.2)
  z_sm <- sweep(abs(sweep(boot_sm, 2, colMeans(boot_sm), "-")), 2, pmax(apply(boot_sm, 2, sd), 1e-8), "/")
  crit_uniform_95 <- as.numeric(quantile(apply(z_sm, 1, max), 0.95))

  list(
    n_total = nrow(d),
    n_men = n_m,
    n_women = n_f,
    taus = taus_eval,
    qm_obs = as.numeric(pt$qm_obs),
    qf_obs = as.numeric(pt$qf_obs),
    raw_gap = as.numeric(pt$raw_gap),
    raw_gap_se = as.numeric(se_raw),
    struct_male_x = as.numeric(pt$struct_male_x),
    struct_male_x_se = as.numeric(se_sm),
    struct_fem_x = as.numeric(pt$struct_fem_x),
    struct_fem_x_se = as.numeric(se_sf),
    comp_fem_b = as.numeric(pt$comp_fem_b),
    uniform_band_crit95 = crit_uniform_95
  )
}

# CFVM Logit Distribution Regression counterfactual estimator:
# Models F_Y|X(y | x) = Lambda(x' theta(y)) over threshold grid y_grid, averages over X_M
# to form counterfactual CDF F_{Y<F|M>}(y), and inverts to counterfactual quantiles.
estimate_cfvm_gender_dr <- function(d, x_cols, taus_eval = c(0.10, 0.25, 0.50, 0.75, 0.90), n_y = 35, n_boot = 25, seed = 2014) {
  set.seed(seed)
  men <- d[d$female == 0, ]
  wom <- d[d$female == 1, ]

  ym <- men$logw; wm <- men$ew
  yf <- wom$logw; wf <- wom$ew

  keep_cols <- c()
  for (cn in x_cols) {
    if ((cn %in% names(d)) && sd(men[[cn]]) > 1e-8 && sd(wom[[cn]]) > 1e-8) {
      keep_cols <- c(keep_cols, cn)
    }
  }
  Xm <- cbind(1.0, as.matrix(men[, keep_cols, drop = FALSE]))
  Xf <- cbind(1.0, as.matrix(wom[, keep_cols, drop = FALSE]))

  y_grid <- as.numeric(quantile(d$logw, probs = seq(0.02, 0.98, length.out = n_y)))

  eval_dr <- function(Xm_u, ym_u, wm_u, Xf_u, yf_u, wf_u) {
    wm_n <- wm_u / sum(wm_u)
    wf_n <- wf_u / sum(wf_u)
    cdf_mm <- numeric(n_y)
    cdf_fm <- numeric(n_y)
    cdf_ff <- numeric(n_y)
    cdf_mf <- numeric(n_y)

    for (k in seq_len(n_y)) {
      yk <- y_grid[k]
      im <- as.numeric(ym_u <= yk)
      if_w <- as.numeric(yf_u <= yk)

      if (mean(im) < 0.005 || mean(im) > 0.995) {
        pm_m <- rep(mean(im), nrow(Xm_u))
        pm_f <- rep(mean(im), nrow(Xf_u))
      } else {
        gm <- suppressWarnings(glm.fit(Xm_u, im, weights = wm_u, family = binomial(link = "logit")))
        bm <- gm$coefficients; bm[is.na(bm)] <- 0.0
        pm_m <- plogis(as.vector(Xm_u %*% bm))
        pm_f <- plogis(as.vector(Xf_u %*% bm))
      }

      if (mean(if_w) < 0.005 || mean(if_w) > 0.995) {
        pf_m <- rep(mean(if_w), nrow(Xm_u))
        pf_f <- rep(mean(if_w), nrow(Xf_u))
      } else {
        gf <- suppressWarnings(glm.fit(Xf_u, if_w, weights = wf_u, family = binomial(link = "logit")))
        bf <- gf$coefficients; bf[is.na(bf)] <- 0.0
        pf_m <- plogis(as.vector(Xm_u %*% bf))
        pf_f <- plogis(as.vector(Xf_u %*% bf))
      }

      cdf_mm[k] <- sum(wm_n * pm_m)
      cdf_fm[k] <- sum(wm_n * pf_m)
      cdf_ff[k] <- sum(wf_n * pf_f)
      cdf_mf[k] <- sum(wf_n * pm_f)
    }
    # Rearrangement (monotonization) per Chernozhukov, Fernandez-Val & Galichon (2010)
    cdf_mm <- cummax(cdf_mm)
    cdf_fm <- cummax(cdf_fm)
    cdf_ff <- cummax(cdf_ff)
    cdf_mf <- cummax(cdf_mf)

    q_mm <- approx(cdf_mm, y_grid, xout = taus_eval, rule = 2, ties = "ordered")$y
    q_fm <- approx(cdf_fm, y_grid, xout = taus_eval, rule = 2, ties = "ordered")$y
    q_ff <- approx(cdf_ff, y_grid, xout = taus_eval, rule = 2, ties = "ordered")$y
    q_mf <- approx(cdf_mf, y_grid, xout = taus_eval, rule = 2, ties = "ordered")$y

    list(
      struct_male_x = q_fm - q_mm,
      struct_fem_x = q_ff - q_mf
    )
  }

  pt <- eval_dr(Xm, ym, wm, Xf, yf, wf)

  n_m <- nrow(Xm); n_f <- nrow(Xf)
  sub_m <- if (n_m > 8000) sample.int(n_m, 8000) else seq_len(n_m)
  sub_f <- if (n_f > 8000) sample.int(n_f, 8000) else seq_len(n_f)
  scale_avg <- 0.5 * (sqrt(length(sub_m) / n_m) + sqrt(length(sub_f) / n_f))

  boot_sm <- matrix(0, nrow = n_boot, ncol = length(taus_eval))
  for (b in seq_len(n_boot)) {
    wmb <- wm[sub_m] * rexp(length(sub_m), 1.0)
    wfb <- wf[sub_f] * rexp(length(sub_f), 1.0)
    rb <- eval_dr(Xm[sub_m, , drop = FALSE], ym[sub_m], wmb, Xf[sub_f, , drop = FALSE], yf[sub_f], wfb)
    boot_sm[b, ] <- rb$struct_male_x
  }

  list(
    struct_male_x = as.numeric(pt$struct_male_x),
    struct_male_x_se = as.numeric(apply(boot_sm, 2, sd) * scale_avg),
    struct_fem_x = as.numeric(pt$struct_fem_x)
  )
}

tier2_cols <- c(
  "smsa", "nonwhite",
  "grade1to4", "grade5to6", "grade7to8", "grade9", "grade10", "grade11",
  "highschool", "somecollege", "college",
  "egrade1to4", "egrade5to6", "egrade7to8", "egrade9", "egrade10", "egrade11",
  "ehighschool", "esomecollege", "ecollege",
  "exper", "exper2", "exper3", "exper4"
)
tier4_cols <- c(tier2_cols, "partt", "union", "oc2", "oc3", paste0("ind", 2:19))

d79 <- prep_wave(read_dta(file.path(data_dir, "un79rw.dta")), 1979)
d88 <- prep_wave(read_dta(file.path(data_dir, "cps88.dta")), 1988)

cat("Estimating CFVM 1979 (N=", nrow(d79), ")...\n", sep = "")
qr79_t2 <- estimate_cfvm_gender_qr(d79, tier2_cols)
qr79_t4 <- estimate_cfvm_gender_qr(d79, tier4_cols)
dr79_t4 <- estimate_cfvm_gender_dr(d79, tier4_cols)

cat("Estimating CFVM 1988 (N=", nrow(d88), ")...\n", sep = "")
qr88_t2 <- estimate_cfvm_gender_qr(d88, tier2_cols)
qr88_t4 <- estimate_cfvm_gender_qr(d88, tier4_cols)
dr88_t4 <- estimate_cfvm_gender_dr(d88, tier4_cols)

# Also verify CFVM Table 1 / Table C4 intertemporal 1988 - 1979 observed log-wage inequality shifts
m79_q <- qr79_t2$qm_obs; m88_q <- qr88_t2$qm_obs
f79_q <- qr79_t2$qf_obs; f88_q <- qr88_t2$qf_obs

res <- list(
  wave_1979 = list(qr_tier2 = qr79_t2, qr_tier4 = qr79_t4, dr_tier4 = dr79_t4),
  wave_1988 = list(qr_tier2 = qr88_t2, qr_tier4 = qr88_t4, dr_tier4 = dr88_t4),
  intertemporal_88_minus_79 = list(
    men_90_10_change = (m88_q[5] - m88_q[1]) - (m79_q[5] - m79_q[1]),
    men_50_10_change = (m88_q[3] - m88_q[1]) - (m79_q[3] - m79_q[1]),
    men_90_50_change = (m88_q[5] - m88_q[3]) - (m79_q[5] - m79_q[3]),
    women_90_10_change = (f88_q[5] - f88_q[1]) - (f79_q[5] - f79_q[1]),
    women_50_10_change = (f88_q[3] - f88_q[1]) - (f79_q[3] - f79_q[1]),
    women_90_50_change = (f88_q[5] - f88_q[3]) - (f79_q[5] - f79_q[3])
  )
)

# Serialize without external jsonlite requirement if jsonlite absent, or use jsonlite if installed
if (requireNamespace("jsonlite", quietly = TRUE)) {
  writeLines(jsonlite::toJSON(res, auto_unbox = TRUE, pretty = TRUE, digits = 8), out_json)
} else {
  saveRDS(res, sub("\\.json$", ".rds", out_json))
}
cat("Saved", out_json, "\n")
