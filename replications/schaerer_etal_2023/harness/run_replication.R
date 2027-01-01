#!/usr/bin/env Rscript
# Replication harness for Schaerer et al. (2023), OBHDP
# "On the trajectory of discrimination: A meta-analysis and forecasting survey
#  capturing 44 years of field experiments on gender and hiring decisions"
#
# Convention in GPG Wave 2: female_minus_male_sign = TRUE
#   - log callback ratio = ln(callback_F / callback_M)
#   - log odds ratio     = ln(odds_F / odds_M)
#   Negative values penalize female applicants; positive values favour female applicants.
#   (Note: Schaerer et al.'s upstream Rmd computes escalc(ai=MaleSucc, bi=MaleFail,
#    ci=FemaleSucc, di=FemaleFail, measure="OR"), which is male-over-female; thus
#    yi_fm = -yi_schaerer, and OR_schaerer = exp(-yi_fm).)

suppressPackageStartupMessages({
  library(readxl)
  library(metafor)
  library(jsonlite)
})

xlsx_path <- "C:/projects/gender-pay-gap/replications/schaerer_etal_2023/upstream/extracted/Study1_MetaAnalysis_Data.xlsx"
out_json  <- "C:/projects/gender-pay-gap/replications/schaerer_etal_2023/harness/results.json"

raw <- as.data.frame(read_excel(xlsx_path, sheet = "DATA"))
raw$excel_row <- seq_len(nrow(raw)) + 1L

# Compute female-over-male log odds ratio (OR) and log risk/callback ratio (RR)
# Adding 0.5 to all 2x2 cells (`to = "all"`) exactly as in Schaerer et al. line 46.
raw_or <- escalc(
  ai = FemaleSucc, bi = FemaleFail,
  ci = MaleSucc,   di = MaleFail,
  to = "all", measure = "OR", data = raw
)
raw$yi_or_fm <- as.numeric(raw_or$yi)
raw$vi_or    <- as.numeric(raw_or$vi)
raw$se_or    <- sqrt(raw$vi_or)

raw_rr <- escalc(
  ai = FemaleSucc, bi = FemaleFail,
  ci = MaleSucc,   di = MaleFail,
  to = "all", measure = "RR", data = raw
)
raw$yi_rr_fm <- as.numeric(raw_rr$yi)
raw$vi_rr    <- as.numeric(raw_rr$vi)
raw$se_rr    <- sqrt(raw$vi_rr)

# Verify exact identity with negated Schaerer upstream yi
schaerer_orig <- escalc(
  ai = MaleSucc, bi = MaleFail,
  ci = FemaleSucc, di = FemaleFail,
  to = "all", measure = "OR", data = raw
)
stopifnot(max(abs(raw$yi_or_fm - (-as.numeric(schaerer_orig$yi))), na.rm = TRUE) < 1e-12)

dat <- subset(raw, EffectsLevelData == 1)
dat$ApplicYearMost_center <- dat$ApplicYearMost - min(dat$ApplicYearMost, na.rm = TRUE)

calc_i2_mv <- function(res, vi_vec) {
  W <- diag(1 / vi_vec)
  X <- model.matrix(res)
  M <- W - W %*% X %*% solve(t(X) %*% W %*% X) %*% t(X) %*% W
  as.numeric(sum(res$sigma2) / (sum(res$sigma2) + (res$k - res$p) / sum(diag(M)))) * 100
}

extract_mv <- function(res, vi_vec, coef_idx = 1L, n_apps = NA_integer_, year_min = 1976L, year_max = 2020L) {
  est <- as.numeric(res$b[coef_idx, 1])
  se  <- as.numeric(res$se[coef_idx])
  list(
    k            = as.integer(res$k),
    n_studies    = if (!is.null(res$s.nlevels)) as.integer(res$s.nlevels[1]) else NA_integer_,
    n_apps       = as.integer(round(n_apps)),
    est_fm       = est,
    se           = se,
    ci_lb_fm     = as.numeric(res$ci.lb[coef_idx]),
    ci_ub_fm     = as.numeric(res$ci.ub[coef_idx]),
    pval         = as.numeric(res$pval[coef_idx]),
    ratio_fm     = exp(est),
    or_mf_orig   = exp(-est),
    sigma2_study = if (length(res$sigma2) >= 1) as.numeric(res$sigma2[1]) else NA_real_,
    sigma2_eff   = if (length(res$sigma2) >= 2) as.numeric(res$sigma2[2]) else NA_real_,
    i2_pct       = calc_i2_mv(res, vi_vec),
    year_start   = as.integer(year_min),
    year_end     = as.integer(year_max)
  )
}

extract_uni <- function(res, coef_idx = 1L, n_studies = NA_integer_, n_apps = NA_integer_, year_min = 1976L, year_max = 2020L) {
  est <- as.numeric(res$b[coef_idx, 1])
  se  <- as.numeric(res$se[coef_idx])
  list(
    k          = as.integer(res$k),
    n_studies  = as.integer(n_studies),
    n_apps     = as.integer(round(n_apps)),
    est_fm     = est,
    se         = se,
    ci_lb_fm   = as.numeric(res$ci.lb[coef_idx]),
    ci_ub_fm   = as.numeric(res$ci.ub[coef_idx]),
    pval       = as.numeric(res$pval[coef_idx]),
    ratio_fm   = exp(est),
    or_mf_orig = exp(-est),
    tau2       = as.numeric(res$tau2),
    i2_pct     = as.numeric(res$I2),
    year_start = as.integer(year_min),
    year_end   = as.integer(year_max)
  )
}

total_apps_dat <- sum(subset(raw, StudyLevelData == 1 & !duplicated(StudyID))$SampleSize, na.rm = TRUE)

models <- list()

# 1. Pooled all jobs (1976-2020): Multilevel RE (OR & RR) and Univariate K&H (OR & RR)
m1a_or_mv <- rma.mv(yi = yi_or_fm, V = vi_or, random = ~ 1 | StudyID/UniqueID, data = dat)
models$pooled_all_jobs_multilevel_or <- extract_mv(m1a_or_mv, dat$vi_or, 1L, total_apps_dat, 1976L, 2020L)

m1a_rr_mv <- rma.mv(yi = yi_rr_fm, V = vi_rr, random = ~ 1 | StudyID/UniqueID, data = dat)
models$pooled_all_jobs_multilevel_rr <- extract_mv(m1a_rr_mv, dat$vi_rr, 1L, total_apps_dat, 1976L, 2020L)

m1a_or_uni <- rma(yi = yi_or_fm, vi = vi_or, test = "knha", data = dat)
models$pooled_all_jobs_univariate_or <- extract_uni(m1a_or_uni, 1L, length(unique(dat$StudyID)), total_apps_dat, 1976L, 2020L)

m1a_rr_uni <- rma(yi = yi_rr_fm, vi = vi_rr, test = "knha", data = dat)
models$pooled_all_jobs_univariate_rr <- extract_uni(m1a_rr_uni, 1L, length(unique(dat$StudyID)), total_apps_dat, 1976L, 2020L)

# Independent DVs sensitivity (MultipDVs == 0)
dat_indep <- subset(dat, MultipDVs == 0)
m1a_sens <- rma.mv(yi = yi_or_fm, V = vi_or, random = ~ 1 | StudyID/UniqueID, data = dat_indep)
models$pooled_indep_dvs_multilevel_or <- extract_mv(m1a_sens, dat_indep$vi_or, 1L, sum(dat_indep$SampleSize, na.rm = TRUE), 1976L, 2020L)

# 2. By occupational gender typing (JobStereotype: 0 = Female-typed, 1 = Male-typed, 2 = Neutral/Balanced)
sub_fem  <- subset(dat, JobStereotype == 0)
sub_male <- subset(dat, JobStereotype == 1)
sub_mix  <- subset(dat, JobStereotype == 2)
sub_nonf <- subset(dat, NonFemaleTyped == 1)

m_fem_or  <- rma.mv(yi = yi_or_fm, V = vi_or, random = ~ 1 | StudyID/UniqueID, data = sub_fem)
m_fem_rr  <- rma.mv(yi = yi_rr_fm, V = vi_rr, random = ~ 1 | StudyID/UniqueID, data = sub_fem)
m_male_or <- rma.mv(yi = yi_or_fm, V = vi_or, random = ~ 1 | StudyID/UniqueID, data = sub_male)
m_male_rr <- rma.mv(yi = yi_rr_fm, V = vi_rr, random = ~ 1 | StudyID/UniqueID, data = sub_male)
m_mix_or  <- rma.mv(yi = yi_or_fm, V = vi_or, random = ~ 1 | StudyID/UniqueID, data = sub_mix)
m_mix_rr  <- rma.mv(yi = yi_rr_fm, V = vi_rr, random = ~ 1 | StudyID/UniqueID, data = sub_mix)
m_nonf_or <- rma.mv(yi = yi_or_fm, V = vi_or, random = ~ 1 | StudyID/UniqueID, data = sub_nonf)
m_nonf_rr <- rma.mv(yi = yi_rr_fm, V = vi_rr, random = ~ 1 | StudyID/UniqueID, data = sub_nonf)

models$female_typed_multilevel_or <- extract_mv(m_fem_or,  sub_fem$vi_or,  1L, sum(sub_fem$SampleSize, na.rm = TRUE), min(sub_fem$ApplicYearMost), max(sub_fem$ApplicYearMost))
models$female_typed_multilevel_rr <- extract_mv(m_fem_rr,  sub_fem$vi_rr,  1L, sum(sub_fem$SampleSize, na.rm = TRUE), min(sub_fem$ApplicYearMost), max(sub_fem$ApplicYearMost))
models$male_typed_multilevel_or   <- extract_mv(m_male_or, sub_male$vi_or, 1L, sum(sub_male$SampleSize, na.rm = TRUE), min(sub_male$ApplicYearMost), max(sub_male$ApplicYearMost))
models$male_typed_multilevel_rr   <- extract_mv(m_male_rr, sub_male$vi_rr, 1L, sum(sub_male$SampleSize, na.rm = TRUE), min(sub_male$ApplicYearMost), max(sub_male$ApplicYearMost))
models$neutral_typed_multilevel_or <- extract_mv(m_mix_or, sub_mix$vi_or,  1L, sum(sub_mix$SampleSize, na.rm = TRUE), min(sub_mix$ApplicYearMost), max(sub_mix$ApplicYearMost))
models$neutral_typed_multilevel_rr <- extract_mv(m_mix_rr, sub_mix$vi_rr,  1L, sum(sub_mix$SampleSize, na.rm = TRUE), min(sub_mix$ApplicYearMost), max(sub_mix$ApplicYearMost))
models$non_female_typed_multilevel_or <- extract_mv(m_nonf_or, sub_nonf$vi_or, 1L, sum(sub_nonf$SampleSize, na.rm = TRUE), min(sub_nonf$ApplicYearMost), max(sub_nonf$ApplicYearMost))
models$non_female_typed_multilevel_rr <- extract_mv(m_nonf_rr, sub_nonf$vi_rr, 1L, sum(sub_nonf$SampleSize, na.rm = TRUE), min(sub_nonf$ApplicYearMost), max(sub_nonf$ApplicYearMost))

# Hypothesis 2 Model 2a contrast: NonFemaleTyped slope (difference relative to female-typed jobs)
m2a <- rma.mv(yi = yi_or_fm, V = vi_or, random = ~ 1 | StudyID/UniqueID, mods = ~ NonFemaleTyped, data = dat)
models$h2_model2a_nonfemale_diff_or <- extract_mv(m2a, dat$vi_or, 2L, total_apps_dat, 1976L, 2020L)

# 3. Hypothesis 3 time trend (1976-2020) and decade/period bins (Figure 4 & Pre/Post 2009)
m3a <- rma.mv(yi = yi_or_fm, V = vi_or, random = ~ 1 | StudyID/UniqueID, mods = ~ ApplicYearMost_center, data = sub_nonf)
models$h3_model3a_annual_slope_nonfemale_or <- extract_mv(m3a, sub_nonf$vi_or, 2L, sum(sub_nonf$SampleSize, na.rm = TRUE), 1976L, 2020L)

m3b <- rma.mv(yi = yi_or_fm, V = vi_or, random = ~ 1 | StudyID/UniqueID,
              mods = ~ ApplicYearMost_center + AuthFemProp + IneqIndex + Moderators, data = sub_nonf)
models$h3_model3b_annual_slope_nonfemale_or <- extract_mv(m3b, sub_nonf$vi_or, 2L, sum(sub_nonf$SampleSize, na.rm = TRUE), 1976L, 2020L)

# Five historical periods matching Schaerer et al. Figure 4:
# [1976, 1990], [1991, 1999], [2000, 2008], [2009, 2017], [2018, 2020]
period_defs <- list(
  list(key = "period_1976_1990", lo = 1976L, hi = 1990L),
  list(key = "period_1991_1999", lo = 1991L, hi = 1999L),
  list(key = "period_2000_2008", lo = 2000L, hi = 2008L),
  list(key = "period_2009_2017", lo = 2009L, hi = 2017L),
  list(key = "period_2018_2020", lo = 2018L, hi = 2020L),
  list(key = "era_pre2009_1976_2008", lo = 1976L, hi = 2008L),
  list(key = "era_post2009_2009_2020", lo = 2009L, hi = 2020L)
)

periods_out <- list()
for (pd in period_defs) {
  sb_all  <- subset(dat, ApplicYearMost >= pd$lo & ApplicYearMost <= pd$hi)
  sb_nonf <- subset(dat, ApplicYearMost >= pd$lo & ApplicYearMost <= pd$hi & NonFemaleTyped == 1)
  sb_male <- subset(dat, ApplicYearMost >= pd$lo & ApplicYearMost <= pd$hi & JobStereotype == 1)
  sb_mix  <- subset(dat, ApplicYearMost >= pd$lo & ApplicYearMost <= pd$hi & JobStereotype == 2)
  sb_fem  <- subset(dat, ApplicYearMost >= pd$lo & ApplicYearMost <= pd$hi & JobStereotype == 0)

  fit_period <- function(sub_df, measure_col, var_col) {
    if (nrow(sub_df) == 0) return(NULL)
    if (nrow(sub_df) == 1) {
      est <- sub_df[[measure_col]][1]
      se  <- sqrt(sub_df[[var_col]][1])
      return(list(
        k = 1L, n_studies = 1L, n_apps = as.integer(round(sum(sub_df$SampleSize, na.rm = TRUE))),
        est_fm = est, se = se, ci_lb_fm = est - 1.96 * se, ci_ub_fm = est + 1.96 * se,
        pval = 2 * (1 - pnorm(abs(est / se))), ratio_fm = exp(est), or_mf_orig = exp(-est),
        tau2 = 0, i2_pct = 0, year_start = pd$lo, year_end = pd$hi
      ))
    }
    res <- rma(yi = sub_df[[measure_col]], vi = sub_df[[var_col]], test = "z")
    extract_uni(res, 1L, length(unique(sub_df$StudyID)), sum(sub_df$SampleSize, na.rm = TRUE), pd$lo, pd$hi)
  }

  periods_out[[paste0(pd$key, "_all_or")]]   <- fit_period(sb_all,  "yi_or_fm", "vi_or")
  periods_out[[paste0(pd$key, "_all_rr")]]   <- fit_period(sb_all,  "yi_rr_fm", "vi_rr")
  periods_out[[paste0(pd$key, "_nonf_or")]]  <- fit_period(sb_nonf, "yi_or_fm", "vi_or")
  periods_out[[paste0(pd$key, "_male_or")]]  <- fit_period(sb_male, "yi_or_fm", "vi_or")
  periods_out[[paste0(pd$key, "_mixed_or")]] <- fit_period(sb_mix,  "yi_or_fm", "vi_or")
  periods_out[[paste0(pd$key, "_fem_or")]]   <- fit_period(sb_fem,  "yi_or_fm", "vi_or")
}

# 4. Multilevel PET-PEESE publication bias check (all studies and published studies)
pub_dat <- subset(dat, Published == 1)
m_pet_pub   <- rma.mv(yi = yi_or_fm, V = vi_or, random = ~ 1 | StudyID/UniqueID, mods = ~ sqrt(vi_or), data = pub_dat)
m_peese_pub <- rma.mv(yi = yi_or_fm, V = vi_or, random = ~ 1 | StudyID/UniqueID, mods = ~ vi_or, data = pub_dat)
models$pet_intercept_published_or   <- extract_mv(m_pet_pub,   pub_dat$vi_or, 1L, sum(pub_dat$SampleSize, na.rm = TRUE), 1976L, 2020L)
models$peese_intercept_published_or <- extract_mv(m_peese_pub, pub_dat$vi_or, 1L, sum(pub_dat$SampleSize, na.rm = TRUE), 1976L, 2020L)

# 5. Extract all 88 study-level aggregate rows (StudyLevelData == 1 across all 85 unique studies)
sl <- subset(raw, StudyLevelData == 1)
study_rows <- vector("list", nrow(sl))
for (i in seq_len(nrow(sl))) {
  r <- sl[i, ]
  study_rows[[i]] <- list(
    excel_row      = as.integer(r$excel_row),
    unique_id      = as.character(r$UniqueID),
    study_num_id   = as.integer(r$StudyID),
    authors        = as.character(r$Authors),
    pub_year       = as.integer(r$PubYear),
    title          = as.character(r$Title),
    journal        = if (is.na(r$Journal)) "" else as.character(r$Journal),
    published      = as.integer(r$Published),
    applic_year    = as.integer(r$ApplicYearMost),
    country        = as.character(r$DataCounty),
    method         = as.character(r$Method),
    dv             = as.character(r$DV),
    condition      = if (is.na(r$Condition)) "Total" else as.character(r$Condition),
    job            = if (is.na(r$Job)) "" else as.character(r$Job),
    job_stereotype = if (is.na(r$JobStereotype)) NA_real_ else as.numeric(r$JobStereotype),
    sample_size    = as.integer(round(r$SampleSize)),
    female_n       = as.numeric(r$FemaleN),
    male_n         = as.numeric(r$MaleN),
    female_succ    = as.numeric(r$FemaleSucc),
    male_succ      = as.numeric(r$MaleSucc),
    female_prop    = as.numeric(r$FemaleProp),
    male_prop      = as.numeric(r$MaleProp),
    log_rr_fm      = as.numeric(r$yi_rr_fm),
    se_rr          = as.numeric(r$se_rr),
    log_or_fm      = as.numeric(r$yi_or_fm),
    se_or          = as.numeric(r$se_or)
  )
}

# Univariate RE across the 85 deduplicated primary study-level rows
sl_dedup <- sl[!duplicated(sl$StudyID), ]
m_sl_rr <- rma(yi = yi_rr_fm, vi = vi_rr, test = "knha", data = sl_dedup)
m_sl_or <- rma(yi = yi_or_fm, vi = vi_or, test = "knha", data = sl_dedup)
models$studylevel_85studies_re_rr <- extract_uni(m_sl_rr, 1L, nrow(sl_dedup), sum(sl_dedup$SampleSize, na.rm = TRUE), 1976L, 2020L)
models$studylevel_85studies_re_or <- extract_uni(m_sl_or, 1L, nrow(sl_dedup), sum(sl_dedup$SampleSize, na.rm = TRUE), 1976L, 2020L)

out <- list(
  meta = list(
    study_id = "schaerer_etal_2023",
    n_effects = nrow(dat),
    n_studies = length(unique(dat$StudyID)),
    n_studylevel_rows = nrow(sl),
    total_applications = as.integer(round(total_apps_dat))
  ),
  models = models,
  periods = periods_out,
  study_level_rows = study_rows
)

writeLines(toJSON(out, auto_unbox = TRUE, pretty = TRUE, digits = 8), out_json)

cat(sprintf("Schaerer et al. (2023) replication complete: k=%d effects across %d studies (N=%d apps)\n",
            nrow(dat), length(unique(dat$StudyID)), as.integer(round(total_apps_dat))))
cat(sprintf("  Model 1a Multilevel log-OR (F vs M): %.4f (SE %.4f), OR_F/M=%.3f [Schaerer OR_M/F=%.3f]\n",
            models$pooled_all_jobs_multilevel_or$est_fm, models$pooled_all_jobs_multilevel_or$se,
            models$pooled_all_jobs_multilevel_or$ratio_fm, models$pooled_all_jobs_multilevel_or$or_mf_orig))
cat(sprintf("  Female-typed log-OR (F vs M):        %.4f (SE %.4f), OR_F/M=%.3f [OR_M/F=%.3f]\n",
            models$female_typed_multilevel_or$est_fm, models$female_typed_multilevel_or$se,
            models$female_typed_multilevel_or$ratio_fm, models$female_typed_multilevel_or$or_mf_orig))
cat(sprintf("  Male-typed log-OR (F vs M):          %.4f (SE %.4f), OR_F/M=%.3f [OR_M/F=%.3f]\n",
            models$male_typed_multilevel_or$est_fm, models$male_typed_multilevel_or$se,
            models$male_typed_multilevel_or$ratio_fm, models$male_typed_multilevel_or$or_mf_orig))
cat(sprintf("  Neutral-typed log-OR (F vs M):       %.4f (SE %.4f), OR_F/M=%.3f [OR_M/F=%.3f]\n",
            models$neutral_typed_multilevel_or$est_fm, models$neutral_typed_multilevel_or$se,
            models$neutral_typed_multilevel_or$ratio_fm, models$neutral_typed_multilevel_or$or_mf_orig))
cat(sprintf("  H3 Model 3a annual slope (F vs M):   %+.5f/yr (SE %.5f, p=%.4f)\n",
            models$h3_model3a_annual_slope_nonfemale_or$est_fm,
            models$h3_model3a_annual_slope_nonfemale_or$se,
            models$h3_model3a_annual_slope_nonfemale_or$pval))
