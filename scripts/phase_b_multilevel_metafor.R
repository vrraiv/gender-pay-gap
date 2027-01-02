# SPDX-License-Identifier: MIT
# Phase B multilevel REML meta-analysis (metafor::rma.mv) and within-study counterfactual
# fixed effects (fixest::feols). Stage 0 revision: CR2 small-cluster inference, identical-sample
# cells, dataset-frame clustering, and explicit sensitivity variants.

suppressPackageStartupMessages({
  library(metafor)
  library(fixest)
  library(jsonlite)
  library(clubSandwich)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("Usage: Rscript phase_b_multilevel_metafor.R <input_dir> <output_json>")
}
input_dir <- args[[1]]
output_json <- args[[2]]

TIERS <- c(
  "tier1_unconditional_total_gap",
  "tier2_schooling_and_age_cohort",
  "tier2b_field_of_study",
  "tier3_experience_and_hours_mediators",
  "tier3b_family_mediators_only",
  "tier4_job_and_firm_colliders"
)
REF_TIER <- "tier2_schooling_and_age_cohort"

calc_typ_sampling_var <- function(vi) {
  k <- length(vi)
  if (k <= 1) return(mean(vi))
  wi <- 1.0 / vi
  sum_w <- sum(wi)
  denom <- (sum_w^2) - sum(wi^2)
  if (denom <= 0) return(mean(vi))
  ((k - 1.0) * sum_w) / denom
}

num_or_na <- function(expr) {
  tryCatch(as.numeric(expr), error = function(e) NA_real_, warning = function(w) NA_real_)
}

# Pool one set of effects. cluster_col sets the robust-variance clusters; frame_col (optional)
# adds a fourth level (dataset frame) above study.
fit_pool <- function(df, cluster_col = "study_id", frame_col = NULL) {
  k <- nrow(df)
  if (k == 0) return(NULL)
  df$row_id <- seq_len(k)
  cl <- as.character(df[[cluster_col]])
  n_cl <- length(unique(cl))
  n_studies <- length(unique(df$study_id))
  if (k == 1) {
    se1 <- sqrt(df$vi[1])
    return(list(
      k = 1L, n_studies = 1L, n_clusters = 1L, estimate = df$effect_size[1],
      robust_se = se1, cr2_se = NA_real_, cr2_df = NA_real_, cr2_p = NA_real_,
      cr2_ci_low = NA_real_, cr2_ci_high = NA_real_, model_se = se1,
      ci_low = df$effect_size[1] - 1.96 * se1, ci_high = df$effect_size[1] + 1.96 * se1,
      p_value = 2 * pnorm(-abs(df$effect_size[1] / se1)),
      sigma2_between = 0.0, sigma2_within = 0.0, sigma2_frame = NA_real_,
      i2_between_pct = 0.0, i2_within_pct = 0.0, i2_total_pct = 0.0
    ))
  }
  rand_f <- if (is.null(frame_col)) {
    ~ 1 | study_id / row_id
  } else {
    as.formula(paste("~ 1 |", frame_col, "/ study_id / row_id"))
  }
  fit <- tryCatch(
    rma.mv(
      yi = effect_size, V = vi, random = rand_f, method = "REML", data = df,
      control = list(optimizer = "nlminb", iter.max = 500, rel.tol = 1e-8)
    ),
    error = function(e) NULL
  )
  if (is.null(fit)) {
    uni <- rma.uni(yi = effect_size, vi = vi, method = "DL", data = df)
    return(list(
      k = as.integer(k), n_studies = as.integer(n_studies), n_clusters = as.integer(n_cl),
      estimate = as.numeric(uni$beta[1]), robust_se = as.numeric(uni$se[1]),
      cr2_se = NA_real_, cr2_df = NA_real_, cr2_p = NA_real_,
      cr2_ci_low = NA_real_, cr2_ci_high = NA_real_, model_se = as.numeric(uni$se[1]),
      ci_low = as.numeric(uni$ci.lb[1]), ci_high = as.numeric(uni$ci.ub[1]),
      p_value = as.numeric(uni$pval[1]), sigma2_between = as.numeric(uni$tau2),
      sigma2_within = 0.0, sigma2_frame = NA_real_, i2_between_pct = as.numeric(uni$I2),
      i2_within_pct = 0.0, i2_total_pct = as.numeric(uni$I2), fallback = "rma.uni_DL"
    ))
  }
  cr2_err <- NULL
  rob1 <- if (n_cl >= 3) tryCatch(robust(fit, cluster = cl), error = function(e) NULL) else NULL
  rob2 <- if (n_cl >= 3) {
    tryCatch(
      robust(fit, cluster = cl, clubSandwich = TRUE),
      error = function(e) {
        cr2_err <<- conditionMessage(e)
        NULL
      }
    )
  } else {
    NULL
  }
  s2 <- as.numeric(fit$sigma2)
  if (length(s2) == 3) {
    s2_frame <- s2[1]; s2_between <- s2[2]; s2_within <- s2[3]
  } else {
    s2_frame <- NA_real_; s2_between <- s2[1]; s2_within <- s2[2]
  }
  s2_typ <- calc_typ_sampling_var(df$vi)
  s2_tot <- sum(s2) + s2_typ
  base <- if (is.null(rob1)) fit else rob1
  list(
    k = as.integer(k), n_studies = as.integer(n_studies), n_clusters = as.integer(n_cl),
    estimate = as.numeric(fit$beta[1]),
    robust_se = if (is.null(rob1)) NA_real_ else as.numeric(rob1$se[1]),
    inference = if (is.null(rob1)) "model_based_fewer_than_3_clusters_or_cr1_failed" else "cr1_study_or_frame_clustered",
    cr2_error = if (is.null(cr2_err)) NA_character_ else cr2_err,
    cr2_se = if (is.null(rob2)) NA_real_ else as.numeric(rob2$se[1]),
    cr2_df = if (is.null(rob2)) NA_real_ else num_or_na(rob2$dfs[1]),
    cr2_p = if (is.null(rob2)) NA_real_ else as.numeric(rob2$pval[1]),
    cr2_ci_low = if (is.null(rob2)) NA_real_ else as.numeric(rob2$ci.lb[1]),
    cr2_ci_high = if (is.null(rob2)) NA_real_ else as.numeric(rob2$ci.ub[1]),
    model_se = as.numeric(fit$se[1]),
    ci_low = as.numeric(base$ci.lb[1]), ci_high = as.numeric(base$ci.ub[1]),
    p_value = as.numeric(base$pval[1]),
    sigma2_between = s2_between, sigma2_within = s2_within, sigma2_frame = s2_frame,
    i2_between_pct = if (s2_tot > 0) 100.0 * s2_between / s2_tot else 0.0,
    i2_within_pct = if (s2_tot > 0) 100.0 * s2_within / s2_tot else 0.0,
    i2_total_pct = if (s2_tot > 0) 100.0 * sum(s2) / s2_tot else 0.0,
    low_df = !is.null(rob2) && !is.na(num_or_na(rob2$dfs[1])) && num_or_na(rob2$dfs[1]) < 4
  )
}

brief <- function(p) {
  if (is.null(p)) return(NULL)
  keep <- intersect(
    c("k", "n_studies", "n_clusters", "estimate", "robust_se", "cr2_se", "cr2_df", "cr2_p",
      "cr2_ci_low", "cr2_ci_high", "cr2_error", "inference", "fallback", "sigma2_between",
      "sigma2_within", "sigma2_frame", "i2_between_pct"),
    names(p)
  )
  out <- p[keep]
  out$low_df <- isTRUE(p$low_df)
  out
}

tier_grid <- function(d, tier_col = "conditioning_tier", cluster_col = "study_id",
                      frame_col = NULL, windows = c("all", "post2000", "post2010")) {
  out <- list()
  cut <- c(all = -Inf, post2000 = 2000, post2010 = 2010)
  for (w in windows) {
    sw <- d[d$mid_year >= cut[[w]], ]
    res <- list()
    for (tn in TIERS) {
      st <- sw[sw[[tier_col]] == tn, ]
      if (nrow(st) >= 2) res[[tn]] <- brief(fit_pool(st, cluster_col, frame_col))
    }
    out[[w]] <- res
  }
  out
}

extract_feols_table <- function(mod) {
  ct <- coeftable(mod)
  terms <- rownames(ct)
  out <- vector("list", length(terms))
  for (i in seq_along(terms)) {
    out[[i]] <- list(
      term = terms[i], coef = as.numeric(ct[i, 1]), std_error = as.numeric(ct[i, 2]),
      t_stat = as.numeric(ct[i, 3]), p_value = as.numeric(ct[i, 4])
    )
  }
  out
}

# Within-cell paired counterfactual contrasts. Cells are study x country x period x pay group
# (loose) plus the identical estimation sample size (strict). Only cells with two or more tiers
# contribute identifying variation.
within_cell_fe <- function(d, cell_col, s2_floor, tier_col = "conditioning_tier") {
  d <- d[!is.na(d[[cell_col]]), ]
  n_tiers <- tapply(d[[tier_col]], d[[cell_col]], function(x) length(unique(x)))
  keep <- names(n_tiers[n_tiers >= 2])
  w <- d[d[[cell_col]] %in% keep, ]
  res <- list(k = nrow(w), n_cells = length(unique(w[[cell_col]])),
              n_studies = length(unique(w$study_id)))
  if (nrow(w) < 10 || res$n_studies < 3) {
    res$note <- "too few paired rows or studies for inference"
    return(res)
  }
  w$w_stab <- 1.0 / (w$vi + s2_floor)
  res$weight_cv <- sd(w$w_stab) / mean(w$w_stab)
  fml <- as.formula(paste0("effect_size ~ i(", tier_col, ", ref = '", REF_TIER, "') | ", cell_col))
  m_unw <- tryCatch(feols(fml, data = w, cluster = ~study_id), error = function(e) NULL)
  m_w <- tryCatch(feols(fml, data = w, weights = ~w_stab, cluster = ~study_id),
                  error = function(e) NULL)
  if (!is.null(m_unw)) {
    res$within_r2_unweighted <- num_or_na(r2(m_unw, "wr2"))
    res$tier_contrasts_vs_tier2_unweighted <- extract_feols_table(m_unw)
  }
  if (!is.null(m_w)) {
    res$within_r2_weighted <- num_or_na(r2(m_w, "wr2"))
    res$tier_contrasts_vs_tier2_weighted <- extract_feols_table(m_w)
  }
  res$tier_counts <- as.list(table(w[[tier_col]]))
  # Identifying support: studies with a cell that holds both the reference tier and the tier.
  support <- list()
  for (tn in setdiff(unique(w[[tier_col]]), REF_TIER)) {
    cells_both <- names(n_tiers[n_tiers >= 2])
    ok_cells <- cells_both[sapply(cells_both, function(cc) {
      tt <- w[[tier_col]][w[[cell_col]] == cc]
      (REF_TIER %in% tt) && (tn %in% tt)
    })]
    n_id <- length(unique(w$study_id[w[[cell_col]] %in% ok_cells]))
    support[[tn]] <- list(identifying_cells = length(ok_cells), identifying_studies = n_id,
                          inference_suppressed = n_id < 3)
  }
  res$contrast_support <- support
  # Suppress inference for contrasts identified by fewer than three studies.
  blank <- function(tbl) {
    lapply(tbl, function(row) {
      tn <- sub(".*::", "", row$term)
      if (!is.null(support[[tn]]) && isTRUE(support[[tn]]$inference_suppressed)) {
        row$std_error <- NA_real_; row$t_stat <- NA_real_; row$p_value <- NA_real_
      }
      row
    })
  }
  if (!is.null(res$tier_contrasts_vs_tier2_unweighted)) res$tier_contrasts_vs_tier2_unweighted <- blank(res$tier_contrasts_vs_tier2_unweighted)
  if (!is.null(res$tier_contrasts_vs_tier2_weighted)) res$tier_contrasts_vs_tier2_weighted <- blank(res$tier_contrasts_vs_tier2_weighted)
  res
}

covariate_within_fe <- function(d, cell_col, s2_floor, tier_col = "conditioning_tier") {
  d <- d[!is.na(d[[cell_col]]), ]
  n_tiers <- tapply(d[[tier_col]], d[[cell_col]], function(x) length(unique(x)))
  w <- d[d[[cell_col]] %in% names(n_tiers[n_tiers >= 2]), ]
  cov_candidates <- c(
    "controls_education", "controls_potential_exp", "controls_actual_exp",
    "controls_tenure", "controls_hours", "controls_occupation", "controls_industry",
    "controls_union", "controls_firm_fe", "controls_children_marital",
    "controls_selection", "is_hourly_pay"
  )
  kept <- cov_candidates[sapply(cov_candidates, function(m) m %in% names(w) && sd(w[[m]], na.rm = TRUE) > 1e-8)]
  if (nrow(w) < 10 || length(unique(w$study_id)) < 3 || length(kept) == 0) {
    return(list(k = nrow(w), note = "insufficient variation"))
  }
  w$w_stab <- 1.0 / (w$vi + s2_floor)
  fml <- as.formula(paste("effect_size ~", paste(kept, collapse = " + "), "|", cell_col))
  m <- tryCatch(feols(fml, data = w, weights = ~w_stab, cluster = ~study_id), error = function(e) NULL)
  if (is.null(m)) return(list(k = nrow(w), note = "feols failed"))
  list(
    k = nrow(w), n_cells = length(unique(w[[cell_col]])),
    n_studies = length(unique(w$study_id)), within_r2 = num_or_na(r2(m, "wr2")),
    coefficients = extract_feols_table(m)
  )
}

out <- list()

# --- 1. Log wage gap: headline pool, sensitivity variants, counterfactual FE ---
wage_path <- file.path(input_dir, "wage_lvl.csv")
if (file.exists(wage_path)) {
  alld <- read.csv(wage_path, stringsAsFactors = FALSE)
  alld$cell_strict[!is.na(alld$cell_strict) & alld$cell_strict == ""] <- NA
  alld$is_benchmark <- tolower(as.character(alld$is_benchmark)) == "true"
  alld$has_field_of_study <- tolower(as.character(alld$has_field_of_study)) == "true"
  alld$row_id <- seq_len(nrow(alld))
  wdf <- alld[!alld$is_benchmark, ]
  overall <- fit_pool(wdf)
  s2_floor <- max(if (!is.null(overall)) overall$sigma2_within else 0.0004, 0.0004)

  mod_cols <- c(
    "is_hourly_pay", "controls_education", "controls_actual_exp", "controls_potential_exp",
    "controls_tenure",
    "controls_hours", "controls_occupation", "controls_industry", "controls_union",
    "controls_firm_fe", "controls_children_marital", "controls_selection",
    "decade_post_2000", "is_canada", "is_replicated"
  )
  kept_mods <- mod_cols[sapply(mod_cols, function(m) m %in% names(wdf) && sd(wdf[[m]], na.rm = TRUE) > 1e-8)]
  mv_reg <- tryCatch({
    mfit <- rma.mv(
      yi = effect_size, V = vi, mods = as.formula(paste("~", paste(kept_mods, collapse = " + "))),
      random = ~ 1 | study_id / row_id, method = "REML", data = wdf,
      control = list(optimizer = "nlminb", iter.max = 500)
    )
    mrob <- robust(mfit, cluster = wdf$study_id)
    mrob2 <- tryCatch(robust(mfit, cluster = wdf$study_id, clubSandwich = TRUE), error = function(e) NULL)
    rn <- rownames(mrob$beta)
    coefs <- vector("list", length(rn))
    for (i in seq_along(rn)) {
      coefs[[i]] <- list(
        term = rn[i], coef = as.numeric(mrob$beta[i]), robust_se = as.numeric(mrob$se[i]),
        cr2_se = if (is.null(mrob2)) NA_real_ else as.numeric(mrob2$se[i]),
        cr2_p = if (is.null(mrob2)) NA_real_ else as.numeric(mrob2$pval[i]),
        cr2_df = if (is.null(mrob2)) NA_real_ else num_or_na(mrob2$dfs[i]),
        model_se = as.numeric(mfit$se[i]), t_stat = as.numeric(mrob$zval[i]),
        p_value = as.numeric(mrob$pval[i])
      )
    }
    list(k = as.integer(nrow(wdf)), n_studies = as.integer(length(unique(wdf$study_id))),
         sigma2_between = as.numeric(mfit$sigma2[1]), sigma2_within = as.numeric(mfit$sigma2[2]),
         coefficients = coefs)
  }, error = function(e) list(error = conditionMessage(e)))

  # Sensitivity variants (all years and post-2010 only, to bound run time).
  variants <- list(
    main = list(d = wdf),
    with_project_benchmarks = list(d = alld),
    published_only = list(d = wdf[wdf$source_type == "published", ]),
    replicated_only = list(d = wdf[wdf$source_type != "published", ]),
    published_plus_replicated_original = list(d = wdf[wdf$source_type %in% c("published", "replicated_original"), ]),
    drop_children_marital_specs = list(d = wdf[wdf$controls_children_marital == 0, ]),
    legacy_tiers_family_in_tier2 = list(d = wdf, tier_col = "conditioning_tier_legacy"),
    dataset_frame_clustered_cr = list(d = wdf, cluster_col = "dataset_frame"),
    four_level_dataset_frame_row = list(d = wdf, frame_col = "dataset_frame_row", cluster_col = "dataset_frame_row"),
    drop_field_of_study_any_tier = list(d = wdf[!wdf$has_field_of_study, ])
  )
  sens <- list()
  for (vn in names(variants)) {
    v <- variants[[vn]]
    sens[[vn]] <- tryCatch(
      tier_grid(
        v$d,
        tier_col = if (is.null(v$tier_col)) "conditioning_tier" else v$tier_col,
        cluster_col = if (is.null(v$cluster_col)) "study_id" else v$cluster_col,
        frame_col = v$frame_col, windows = c("all", "post2010")
      ),
      error = function(e) list(error = conditionMessage(e))
    )
  }
  overall_4lvl <- tryCatch(
    brief(fit_pool(wdf, cluster_col = "dataset_frame_row", frame_col = "dataset_frame_row")),
    error = function(e) NULL
  )
  overall_frame_cr <- tryCatch(brief(fit_pool(wdf, cluster_col = "dataset_frame")), error = function(e) NULL)

  # Counterfactual fixed effects on identical estimation samples and on looser cells.
  within <- list(
    strict_identical_sample = list(
      all_years = within_cell_fe(wdf, "cell_strict", s2_floor),
      post_2000 = within_cell_fe(wdf[wdf$mid_year >= 2000, ], "cell_strict", s2_floor),
      covariates_all_years = covariate_within_fe(wdf, "cell_strict", s2_floor)
    ),
    loose_cells_same_pay_group = list(
      all_years = within_cell_fe(wdf, "cell_loose", s2_floor),
      post_2000 = within_cell_fe(wdf[wdf$mid_year >= 2000, ], "cell_loose", s2_floor),
      covariates_all_years = covariate_within_fe(wdf, "cell_loose", s2_floor)
    ),
    strict_identical_sample_legacy_tiers = list(
      all_years = within_cell_fe(wdf, "cell_strict", s2_floor, tier_col = "conditioning_tier_legacy")
    )
  )

  # Year-cutoff specification curve and decade trajectory (headline variant).
  cutoff_curve <- list()
  for (cy in c(1960, 1970, 1980, 1990, 1995, 2000, 2005, 2010, 2015, 2020)) {
    sub_c <- wdf[wdf$mid_year >= cy, ]
    tier_res <- list()
    for (tn in TIERS) {
      st <- sub_c[sub_c$conditioning_tier == tn, ]
      if (nrow(st) >= 2) tier_res[[tn]] <- brief(fit_pool(st))
    }
    cutoff_curve[[paste0("since_", cy)]] <- list(
      cutoff_year = as.integer(cy), total_k = as.integer(nrow(sub_c)),
      total_studies = as.integer(length(unique(sub_c$study_id))), tiers = tier_res
    )
  }
  decade_bins <- list(
    list(label = "pre_1980", lo = 1900, hi = 1979.99),
    list(label = "1980_1989", lo = 1980, hi = 1989.99),
    list(label = "1990_1999", lo = 1990, hi = 1999.99),
    list(label = "2000_2009", lo = 2000, hi = 2009.99),
    list(label = "2010_2019", lo = 2010, hi = 2019.99),
    list(label = "2020_2026", lo = 2020, hi = 2030.0)
  )
  decade_traj <- list()
  for (db in decade_bins) {
    sub_d <- wdf[wdf$mid_year >= db$lo & wdf$mid_year <= db$hi, ]
    t_res <- list()
    for (tn in TIERS) {
      st <- sub_d[sub_d$conditioning_tier == tn, ]
      if (nrow(st) >= 2) t_res[[tn]] <- brief(fit_pool(st))
    }
    decade_traj[[db$label]] <- t_res
  }

  out$log_wage_gap <- list(
    overall_3level = overall,
    overall_4level_dataset_frame = overall_4lvl,
    overall_dataset_frame_clustered_cr = overall_frame_cr,
    by_tier_all_years_3level = sens$main$all,
    by_tier_post2010_3level = sens$main$post2010,
    by_tier_post2000_3level = tier_grid(wdf, windows = "post2000")$post2000,
    sensitivity_variants = sens,
    multilevel_meta_regression = mv_reg,
    within_study_paired_fe = within,
    year_cutoff_curve_3level = cutoff_curve,
    decade_trajectory_3level = decade_traj
  )
}

# --- 2. Mechanism and policy arms (3-level REML, CR1 and CR2 clustered inference) ---
arm_files <- list(
  child_penalty_pct = "cp_lvl.csv",
  audit_callback_ratio = "aud_df.csv",
  pay_transparency_did = "pt_df.csv",
  salary_history_ban_did = "shb_df.csv",
  equal_pay_act_did_single_study = "epa_df.csv",
  flexibility_wtp_pct = "wtp_df.csv",
  offer_salary_gap = "offer_df.csv"
)
out$other_arms_3level <- list()
for (arm_name in names(arm_files)) {
  fpath <- file.path(input_dir, arm_files[[arm_name]])
  if (file.exists(fpath)) {
    adf <- read.csv(fpath, stringsAsFactors = FALSE)
    if (nrow(adf) >= 2) {
      res_a <- fit_pool(adf)
      if (arm_name == "child_penalty_pct" && "regime" %in% names(adf)) {
        reg_list <- list()
        for (rg in sort(unique(adf$regime))) {
          s_rg <- adf[adf$regime == rg, ]
          if (nrow(s_rg) >= 2) reg_list[[rg]] <- fit_pool(s_rg)
        }
        res_a$by_regime_3level <- reg_list
      }
      out$other_arms_3level[[arm_name]] <- res_a
    }
  }
}
q_path <- file.path(input_dir, "quantiles.csv")
if (file.exists(q_path)) {
  qdf <- read.csv(q_path, stringsAsFactors = FALSE)
  q_out <- list()
  for (qb in c("p10_bottom", "p50_median", "p90_top")) {
    sq <- qdf[qdf$q_bin == qb, ]
    if (nrow(sq) >= 2) q_out[[qb]] <- fit_pool(sq)
  }
  out$other_arms_3level$quantile_glass_ceiling <- q_out
}

writeLines(toJSON(out, auto_unbox = TRUE, pretty = TRUE, digits = 6, na = "null"), con = output_json)
