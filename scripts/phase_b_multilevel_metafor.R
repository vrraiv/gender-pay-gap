# SPDX-License-Identifier: MIT
# Phase B 3-Level REML Meta-Analysis (metafor::rma.mv) & Within-Study Counterfactual Fixed Effects (fixest::feols)

suppressPackageStartupMessages({
  library(metafor)
  library(fixest)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("Usage: Rscript phase_b_multilevel_metafor.R <input_dir> <output_json>")
}
input_dir <- args[[1]]
output_json <- args[[2]]

calc_typ_sampling_var <- function(vi) {
  k <- length(vi)
  if (k <= 1) return(mean(vi))
  wi <- 1.0 / vi
  sum_w <- sum(wi)
  denom <- (sum_w^2) - sum(wi^2)
  if (denom <= 0) return(mean(vi))
  ((k - 1.0) * sum_w) / denom
}

fit_multilevel_pool <- function(df) {
  k <- nrow(df)
  if (k == 0) return(NULL)
  n_studies <- length(unique(df$study_id))
  df$row_id <- seq_len(k)
  if (k == 1) {
    se1 <- sqrt(df$vi[1])
    return(list(
      k = 1L,
      n_studies = 1L,
      estimate = df$effect_size[1],
      robust_se = se1,
      model_se = se1,
      ci_low = df$effect_size[1] - 1.96 * se1,
      ci_high = df$effect_size[1] + 1.96 * se1,
      p_value = 2 * pnorm(-abs(df$effect_size[1] / se1)),
      sigma2_between = 0.0,
      sigma2_within = 0.0,
      i2_between_pct = 0.0,
      i2_within_pct = 0.0,
      i2_total_pct = 0.0
    ))
  }

  fit <- tryCatch(
    rma.mv(
      yi = effect_size,
      V = vi,
      random = ~ 1 | study_id / row_id,
      method = "REML",
      data = df,
      control = list(optimizer = "nlminb", iter.max = 500, rel.tol = 1e-8)
    ),
    error = function(e) {
      tryCatch(
        rma.mv(
          yi = effect_size,
          V = vi,
          random = ~ 1 | study_id / row_id,
          method = "ML",
          data = df
        ),
        error = function(e2) NULL
      )
    }
  )

  if (is.null(fit)) {
    uni <- rma.uni(yi = effect_size, vi = vi, method = "DL", data = df)
    return(list(
      k = as.integer(k),
      n_studies = as.integer(n_studies),
      estimate = as.numeric(uni$beta[1]),
      robust_se = as.numeric(uni$se[1]),
      model_se = as.numeric(uni$se[1]),
      ci_low = as.numeric(uni$ci.lb[1]),
      ci_high = as.numeric(uni$ci.ub[1]),
      p_value = as.numeric(uni$pval[1]),
      sigma2_between = as.numeric(uni$tau2),
      sigma2_within = 0.0,
      i2_between_pct = as.numeric(uni$I2),
      i2_within_pct = 0.0,
      i2_total_pct = as.numeric(uni$I2)
    ))
  }

  rob <- if (n_studies >= 3) {
    tryCatch(robust(fit, cluster = study_id), error = function(e) fit)
  } else {
    fit
  }

  s2_between <- as.numeric(fit$sigma2[1])
  s2_within <- as.numeric(fit$sigma2[2])
  s2_typ <- calc_typ_sampling_var(df$vi)
  s2_tot <- s2_between + s2_within + s2_typ
  i2_b <- if (s2_tot > 0) 100.0 * s2_between / s2_tot else 0.0
  i2_w <- if (s2_tot > 0) 100.0 * s2_within / s2_tot else 0.0

  list(
    k = as.integer(k),
    n_studies = as.integer(n_studies),
    estimate = as.numeric(rob$beta[1]),
    robust_se = as.numeric(rob$se[1]),
    model_se = as.numeric(fit$se[1]),
    ci_low = as.numeric(rob$ci.lb[1]),
    ci_high = as.numeric(rob$ci.ub[1]),
    p_value = as.numeric(rob$pval[1]),
    sigma2_between = s2_between,
    sigma2_within = s2_within,
    i2_between_pct = i2_b,
    i2_within_pct = i2_w,
    i2_total_pct = i2_b + i2_w
  )
}

extract_feols_table <- function(mod) {
  ct <- coeftable(mod)
  terms <- rownames(ct)
  out <- vector("list", length(terms))
  for (i in seq_along(terms)) {
    out[[i]] <- list(
      term = terms[i],
      coef = as.numeric(ct[i, 1]),
      std_error = as.numeric(ct[i, 2]),
      t_stat = as.numeric(ct[i, 3]),
      p_value = as.numeric(ct[i, 4])
    )
  }
  out
}

out <- list()

# --- 1. Log Wage Gap Multilevel & Within-Study Counterfactual Models ---
wage_path <- file.path(input_dir, "wage_lvl.csv")
if (file.exists(wage_path)) {
  wdf <- read.csv(wage_path, stringsAsFactors = FALSE)
  wdf$row_id <- seq_len(nrow(wdf))

  # Overall 3-level variance decomposition
  overall_3lvl <- fit_multilevel_pool(wdf)

  # 3-level pooling by conditioning tier (All years, Post-2000, Post-2010)
  tiers <- c(
    "tier1_unconditional_total_gap",
    "tier2_schooling_and_age_cohort",
    "tier3_experience_and_hours_mediators",
    "tier4_job_and_firm_colliders"
  )
  by_tier_all <- list()
  by_tier_post2000 <- list()
  by_tier_post2010 <- list()
  for (tn in tiers) {
    s_all <- wdf[wdf$conditioning_tier == tn, ]
    if (nrow(s_all) >= 2) by_tier_all[[tn]] <- fit_multilevel_pool(s_all)
    s_2000 <- s_all[s_all$mid_year >= 2000.0, ]
    if (nrow(s_2000) >= 2) by_tier_post2000[[tn]] <- fit_multilevel_pool(s_2000)
    s_2010 <- s_all[s_all$mid_year >= 2010.0, ]
    if (nrow(s_2010) >= 2) by_tier_post2010[[tn]] <- fit_multilevel_pool(s_2010)
  }

  # 3-level REML multivariate specification meta-regression
  mod_cols <- c(
    "is_hourly_pay", "controls_education", "controls_actual_exp",
    "controls_potential_exp", "controls_hours", "controls_occupation",
    "controls_industry", "controls_union", "controls_firm_fe",
    "controls_children_marital", "controls_selection",
    "decade_post_2000", "is_canada", "is_replicated"
  )
  kept_mods <- mod_cols[sapply(mod_cols, function(m) m %in% names(wdf) && sd(wdf[[m]], na.rm = TRUE) > 1e-8)]
  fml_mods <- as.formula(paste("~", paste(kept_mods, collapse = " + ")))

  mv_reg <- tryCatch({
    mfit <- rma.mv(
      yi = effect_size,
      V = vi,
      mods = fml_mods,
      random = ~ 1 | study_id / row_id,
      method = "REML",
      data = wdf,
      control = list(optimizer = "nlminb", iter.max = 500)
    )
    mrob <- robust(mfit, cluster = study_id)
    rn <- rownames(mrob$beta)
    coefs <- vector("list", length(rn))
    for (i in seq_along(rn)) {
      coefs[[i]] <- list(
        term = rn[i],
        coef = as.numeric(mrob$beta[i]),
        robust_se = as.numeric(mrob$se[i]),
        model_se = as.numeric(mfit$se[i]),
        t_stat = as.numeric(mrob$zval[i]),
        p_value = as.numeric(mrob$pval[i])
      )
    }
    list(
      k = as.integer(nrow(wdf)),
      n_studies = as.integer(length(unique(wdf$study_id))),
      sigma2_between = as.numeric(mfit$sigma2[1]),
      sigma2_within = as.numeric(mfit$sigma2[2]),
      coefficients = coefs
    )
  }, error = function(e) list(error = conditionMessage(e)))

  # Within-Study-Country-Period Paired Counterfactual Fixed-Effects Models
  wdf$cell_id <- paste(wdf$study_id, wdf$country, round(wdf$mid_year / 2.0) * 2L, sep = "__")
  tier_per_cell <- tapply(wdf$conditioning_tier, wdf$cell_id, function(x) length(unique(x)))
  multi_cells <- names(tier_per_cell[tier_per_cell >= 2])
  w_within <- wdf[wdf$cell_id %in% multi_cells, ]

  within_fe <- list()
  if (nrow(w_within) >= 10 && length(unique(w_within$study_id)) >= 3) {
    # Stabilized inverse-variance weight bounded by within-study tau2 (~0.02^2 = 0.0004)
    s2_w_floor <- max(if (!is.null(overall_3lvl)) overall_3lvl$sigma2_within else 0.0004, 0.0004)
    w_within$w_stab <- 1.0 / (w_within$vi + s2_w_floor)

    fe_tier_unw <- feols(
      effect_size ~ i(conditioning_tier, ref = "tier2_schooling_and_age_cohort") | cell_id,
      data = w_within,
      cluster = ~study_id
    )
    fe_tier_w <- feols(
      effect_size ~ i(conditioning_tier, ref = "tier2_schooling_and_age_cohort") | cell_id,
      data = w_within,
      weights = ~w_stab,
      cluster = ~study_id
    )

    within_fe$all_years <- list(
      k = as.integer(nrow(w_within)),
      n_cells = as.integer(length(unique(w_within$cell_id))),
      n_studies = as.integer(length(unique(w_within$study_id))),
      within_r2_unweighted = as.numeric(r2(fe_tier_unw, "wr2")),
      within_r2_weighted = as.numeric(r2(fe_tier_w, "wr2")),
      tier_contrasts_vs_tier2_unweighted = extract_feols_table(fe_tier_unw),
      tier_contrasts_vs_tier2_weighted = extract_feols_table(fe_tier_w)
    )

    w_within_mod <- w_within[w_within$mid_year >= 2000.0, ]
    if (nrow(w_within_mod) >= 10 && length(unique(w_within_mod$study_id)) >= 3) {
      fe_mod_w <- feols(
        effect_size ~ i(conditioning_tier, ref = "tier2_schooling_and_age_cohort") | cell_id,
        data = w_within_mod,
        weights = ~w_stab,
        cluster = ~study_id
      )
      fe_mod_unw <- feols(
        effect_size ~ i(conditioning_tier, ref = "tier2_schooling_and_age_cohort") | cell_id,
        data = w_within_mod,
        cluster = ~study_id
      )
      within_fe$post_2000 <- list(
        k = as.integer(nrow(w_within_mod)),
        n_cells = as.integer(length(unique(w_within_mod$cell_id))),
        n_studies = as.integer(length(unique(w_within_mod$study_id))),
        tier_contrasts_vs_tier2_unweighted = extract_feols_table(fe_mod_unw),
        tier_contrasts_vs_tier2_weighted = extract_feols_table(fe_mod_w)
      )
    }

    # Covariate-level within-cell FE regression
    cov_candidates <- c(
      "controls_education", "controls_potential_exp", "controls_actual_exp",
      "controls_tenure", "controls_hours", "controls_occupation",
      "controls_industry", "controls_union", "controls_firm_fe",
      "controls_children_marital", "controls_selection", "is_hourly_pay"
    )
    kept_covs <- cov_candidates[sapply(cov_candidates, function(m) m %in% names(w_within) && sd(w_within[[m]], na.rm = TRUE) > 1e-8)]
    fe_cov_fml <- as.formula(paste("effect_size ~", paste(kept_covs, collapse = " + "), "| cell_id"))
    fe_cov_mod <- tryCatch(
      feols(fe_cov_fml, data = w_within, weights = ~w_stab, cluster = ~study_id),
      error = function(e) NULL
    )
    if (!is.null(fe_cov_mod)) {
      within_fe$within_cell_covariate_fe <- list(
        k = as.integer(nrow(w_within)),
        n_cells = as.integer(length(unique(w_within$cell_id))),
        n_studies = as.integer(length(unique(w_within$study_id))),
        within_r2 = as.numeric(r2(fe_cov_mod, "wr2")),
        coefficients = extract_feols_table(fe_cov_mod)
      )
    }
  }

  # Temporal Cutoff Specification Curve (answering year-cutoff sensitivity empirically)
  cutoffs <- c(1960, 1970, 1980, 1990, 1995, 2000, 2005, 2010, 2015, 2020)
  cutoff_curve <- list()
  for (cy in cutoffs) {
    sub_c <- wdf[wdf$mid_year >= cy, ]
    tier_res <- list()
    for (tn in tiers) {
      st <- sub_c[sub_c$conditioning_tier == tn, ]
      if (nrow(st) >= 2) {
        p_res <- fit_multilevel_pool(st)
        tier_res[[tn]] <- list(
          k = p_res$k,
          n_studies = p_res$n_studies,
          estimate = p_res$estimate,
          robust_se = p_res$robust_se
        )
      }
    }
    cutoff_curve[[paste0("since_", cy)]] <- list(
      cutoff_year = as.integer(cy),
      total_k = as.integer(nrow(sub_c)),
      total_studies = as.integer(length(unique(sub_c$study_id))),
      tiers = tier_res
    )
  }

  # Decade bins trajectory
  decade_bins <- list(
    list(label = "pre_1980", lo = 1900, hi = 1979.99),
    list(label = "1980_1989", lo = 1980, hi = 1989.99),
    list(label = "1990_1999", lo = 1990, hi = 1999.99),
    list(label = "2000_2009", lo = 2000, hi = 2009.99),
    list(label = "2010_2019", lo = 2010, hi = 2019.99),
    list(label = "2020_2026", lo = 2020, hi = 2030.0)
  )
  decade_trajectory <- list()
  for (db in decade_bins) {
    sub_d <- wdf[wdf$mid_year >= db$lo & wdf$mid_year <= db$hi, ]
    t_res <- list()
    for (tn in tiers) {
      st <- sub_d[sub_d$conditioning_tier == tn, ]
      if (nrow(st) >= 2) {
        p_res <- fit_multilevel_pool(st)
        t_res[[tn]] <- list(
          k = p_res$k,
          n_studies = p_res$n_studies,
          estimate = p_res$estimate,
          robust_se = p_res$robust_se
        )
      }
    }
    decade_trajectory[[db$label]] <- t_res
  }

  out$log_wage_gap <- list(
    overall_3level = overall_3lvl,
    by_tier_all_years_3level = by_tier_all,
    by_tier_post2000_3level = by_tier_post2000,
    by_tier_post2010_3level = by_tier_post2010,
    multilevel_meta_regression = mv_reg,
    within_study_paired_fe = within_fe,
    year_cutoff_curve_3level = cutoff_curve,
    decade_trajectory_3level = decade_trajectory
  )
}

# --- 2. Mechanism & Policy Arms (3-Level REML + Cluster-Robust SEs) ---
arm_files <- list(
  child_penalty_pct = "cp_lvl.csv",
  audit_callback_ratio = "aud_df.csv",
  pay_transparency_did = "pt_df.csv",
  salary_history_ban_did = "shb_df.csv",
  equal_pay_and_wage_floor_did = "epa_mw_df.csv",
  flexibility_wtp_pct = "wtp_df.csv"
)

out$other_arms_3level <- list()
for (arm_name in names(arm_files)) {
  fpath <- file.path(input_dir, arm_files[[arm_name]])
  if (file.exists(fpath)) {
    adf <- read.csv(fpath, stringsAsFactors = FALSE)
    if (nrow(adf) >= 2) {
      res_a <- fit_multilevel_pool(adf)
      if (arm_name == "child_penalty_pct" && "regime" %in% names(adf)) {
        reg_list <- list()
        for (rg in sort(unique(adf$regime))) {
          s_rg <- adf[adf$regime == rg, ]
          if (nrow(s_rg) >= 2) reg_list[[rg]] <- fit_multilevel_pool(s_rg)
        }
        res_a$by_regime_3level <- reg_list
      }
      out$other_arms_3level[[arm_name]] <- res_a
    }
  }
}

# Quantiles 3-level
q_path <- file.path(input_dir, "quantiles.csv")
if (file.exists(q_path)) {
  qdf <- read.csv(q_path, stringsAsFactors = FALSE)
  q_out <- list()
  for (qb in c("p10_bottom", "p50_median", "p90_top")) {
    sq <- qdf[qdf$q_bin == qb, ]
    if (nrow(sq) >= 2) q_out[[qb]] <- fit_multilevel_pool(sq)
  }
  out$other_arms_3level$quantile_glass_ceiling <- q_out
}

writeLines(toJSON(out, auto_unbox = TRUE, pretty = TRUE, digits = 6), con = output_json)
