#!/usr/bin/env Rscript
# Replication harness for Park & Oh (2025), Sociological Science
# "Getting a Foot in the Door: A Meta-Analysis of U.S. Audit Studies of Gender Bias in Hiring"
#
# Upstream Rmd uses `meta::metagen(TE=log_dr, seTE=se_log_dr, method.tau="REML", hakn=TRUE)`,
# which is mathematically identical to `metafor::rma(yi=..., sei=..., method="REML", test="knha")`.
# Upstream `dr = disc_m / disc_f`; under GPG Wave 2 `female_minus_male_sign = TRUE`,
# we compute `log_rr_fm = log(disc_f / disc_m) = -log_dr` (negative penalizes women, positive favours women).

suppressPackageStartupMessages({
  library(readxl)
  library(metafor)
  library(dplyr)
  library(jsonlite)
})

base_dir <- "C:/projects/gender-pay-gap/replications/park_oh_2025/upstream/extracted"
out_json <- "C:/projects/gender-pay-gap/replications/park_oh_2025/harness/results.json"

prep_ratios <- function(df, zero_fix = FALSE) {
  df$excel_row <- seq_len(nrow(df)) + 1L
  if (zero_fix) {
    for (col in c("samp_female", "samp_male", "callback_female", "callback_male")) {
      df[[col]] <- ifelse(df[[col]] == 0, 0.5, df[[col]])
    }
  }
  disc_f <- df$callback_female / df$samp_female
  disc_m <- df$callback_male   / df$samp_male
  df$log_rr_fm <- log(disc_f / disc_m)
  df$log_dr_mf <- log(disc_m / disc_f)
  df$se_log_rr <- sqrt((1 / df$callback_female) - (1 / df$samp_female) +
                       (1 / df$callback_male)   - (1 / df$samp_male))
  df$n_total   <- as.integer(round(df$samp_female + df$samp_male))
  df
}

fit_reml_knha <- function(df) {
  res <- rma(yi = log_rr_fm, sei = se_log_rr, method = "REML", test = "knha", data = df)
  est <- as.numeric(res$b[1, 1])
  list(
    k          = as.integer(res$k),
    n_studies  = length(unique(df$sid)),
    n_apps     = as.integer(round(sum(df$samp_female + df$samp_male, na.rm = TRUE))),
    est_fm     = est,
    se         = as.numeric(res$se[1]),
    ci_lb_fm   = as.numeric(res$ci.lb[1]),
    ci_ub_fm   = as.numeric(res$ci.ub[1]),
    pval       = as.numeric(res$pval[1]),
    ratio_fm   = exp(est),
    dr_mf_orig = exp(-est),
    tau2       = as.numeric(res$tau2),
    i2_pct     = as.numeric(res$I2),
    year_start = as.integer(min(df$dat_year_clean, na.rm = TRUE)),
    year_end   = as.integer(max(df$dat_year_clean, na.rm = TRUE))
  )
}

s_df <- prep_ratios(as.data.frame(read_excel(file.path(base_dir, "studylevel.xlsx"))), zero_fix = FALSE)
o_df <- prep_ratios(as.data.frame(read_excel(file.path(base_dir, "occupationlevel.xlsx"))), zero_fix = FALSE)
w_df <- prep_ratios(as.data.frame(read_excel(file.path(base_dir, "occupationlevel_white.xlsx"))), zero_fix = TRUE)
b_df <- prep_ratios(as.data.frame(read_excel(file.path(base_dir, "occupationlevel_black.xlsx"))), zero_fix = TRUE)

models <- list()

# 1. Study-level aggregate across 37 U.S. audit experiments (studylevel.Rmd / Figure 3)
models$studylevel_all_37 <- fit_reml_knha(s_df)

# 2. Occupation-level across 85 cells (occupationlevel.Rmd) and rb==1 robustness (occupationlevel_robust.Rmd)
models$occlevel_all_85    <- fit_reml_knha(o_df)
models$occlevel_robust_rb <- fit_reml_knha(subset(o_df, rb == 1))

# 3. By occupational female share (female_ratio: <33.3% male-dominated, 33.3-66.7% balanced, >66.7% female-dominated)
models$occlevel_male_dom   <- fit_reml_knha(subset(o_df, female_ratio < 33.3333))
models$occlevel_balanced   <- fit_reml_knha(subset(o_df, female_ratio >= 33.3333 & female_ratio <= 66.6667))
models$occlevel_female_dom <- fit_reml_knha(subset(o_df, female_ratio > 66.6667))

# 4. By pregnancy/motherhood status signalled on resume (`preg == "Yes"` vs `"No"`)
models$occlevel_preg_yes <- fit_reml_knha(subset(o_df, preg == "Yes"))
models$occlevel_preg_no  <- fit_reml_knha(subset(o_df, preg == "No"))

# 5. Aggregated occupation-level forest model (Figure 4 in occupationlevel.Rmd)
agg_occ <- o_df %>%
  group_by(occ_clean) %>%
  summarise(
    samp_female     = sum(samp_female, na.rm = TRUE),
    samp_male       = sum(samp_male, na.rm = TRUE),
    callback_female = sum(callback_female, na.rm = TRUE),
    callback_male   = sum(callback_male, na.rm = TRUE),
    dat_year_clean  = round(mean(dat_year_clean, na.rm = TRUE)),
    .groups = "drop"
  ) %>%
  mutate(sid = row_number()) %>%
  as.data.frame()
agg_occ <- prep_ratios(agg_occ, zero_fix = FALSE)
models$occ_aggregated_fig4 <- fit_reml_knha(agg_occ)

# 6. Intersectional race-by-gender occupation-level models (occupationlevel_race.Rmd)
models$occlevel_white_all        <- fit_reml_knha(w_df)
models$occlevel_white_male_dom   <- fit_reml_knha(subset(w_df, female_ratio < 33.3333))
models$occlevel_white_female_dom <- fit_reml_knha(subset(w_df, female_ratio > 66.6667))

models$occlevel_black_all        <- fit_reml_knha(b_df)
models$occlevel_black_male_dom   <- fit_reml_knha(subset(b_df, female_ratio < 33.3333))
models$occlevel_black_female_dom <- fit_reml_knha(subset(b_df, female_ratio > 66.6667))

# 7. Meta-regressions on occupational characteristics (Figure 5 & Appendix Models 1-3)
# Express female_ratio in 0-1 proportion units (per 100pp shift) and per 10pp shift in notes
o_df$female_share_prop <- o_df$female_ratio / 100.0
w_df$female_share_prop <- w_df$female_ratio / 100.0
b_df$female_share_prop <- b_df$female_ratio / 100.0

mr_fshare_all <- rma(yi = log_rr_fm, sei = se_log_rr, mods = ~ female_share_prop, method = "REML", test = "knha", data = o_df)
mr_fshare_w   <- rma(yi = log_rr_fm, sei = se_log_rr, mods = ~ female_share_prop, method = "REML", test = "knha", data = w_df)
mr_fshare_b   <- rma(yi = log_rr_fm, sei = se_log_rr, mods = ~ female_share_prop, method = "REML", test = "knha", data = b_df)
mr_wage_all   <- rma(yi = log_rr_fm, sei = se_log_rr, mods = ~ median_hourly, method = "REML", test = "knha", data = o_df)
mr_full_app3  <- rma(yi = log_rr_fm, sei = se_log_rr,
                     mods = ~ dat_year_clean + race_cat + edu_yrs + preg + female_share_prop + median_hourly + prestige + skill_required,
                     method = "REML", test = "knha", data = o_df)

extract_mr_coef <- function(res, term_name, df_used) {
  rn <- rownames(res$b)
  idx <- which(rn == term_name)
  list(
    term       = term_name,
    k          = as.integer(res$k),
    n_apps     = as.integer(round(sum(df_used$samp_female + df_used$samp_male, na.rm = TRUE))),
    est_fm     = as.numeric(res$b[idx, 1]),
    se         = as.numeric(res$se[idx]),
    ci_lb_fm   = as.numeric(res$ci.lb[idx]),
    ci_ub_fm   = as.numeric(res$ci.ub[idx]),
    pval       = as.numeric(res$pval[idx]),
    year_start = as.integer(min(df_used$dat_year_clean, na.rm = TRUE)),
    year_end   = as.integer(max(df_used$dat_year_clean, na.rm = TRUE))
  )
}

metaregs <- list(
  female_share_slope_all   = extract_mr_coef(mr_fshare_all, "female_share_prop", o_df),
  female_share_slope_white = extract_mr_coef(mr_fshare_w,   "female_share_prop", w_df),
  female_share_slope_black = extract_mr_coef(mr_fshare_b,   "female_share_prop", b_df),
  median_wage_slope_all    = extract_mr_coef(mr_wage_all,   "median_hourly",     o_df),
  full_model_female_share  = extract_mr_coef(mr_full_app3,  "female_share_prop", o_df),
  full_model_preg_yes      = extract_mr_coef(mr_full_app3,  "pregYes",           o_df)
)

# 8. Export all 37 U.S. study-level rows from studylevel.xlsx
study_rows <- vector("list", nrow(s_df))
for (i in seq_len(nrow(s_df))) {
  r <- s_df[i, ]
  study_rows[[i]] <- list(
    excel_row       = as.integer(r$excel_row),
    sid             = as.integer(r$sid),
    author          = as.character(r$author),
    study           = as.character(r$study),
    pub_year        = as.integer(r$pub_year),
    dat_year_clean  = as.integer(r$dat_year_clean),
    samp_female     = as.numeric(r$samp_female),
    samp_male       = as.numeric(r$samp_male),
    callback_female = as.numeric(r$callback_female),
    callback_male   = as.numeric(r$callback_male),
    n_total         = as.integer(r$n_total),
    log_rr_fm       = as.numeric(r$log_rr_fm),
    se_log_rr       = as.numeric(r$se_log_rr)
  )
}

out <- list(
  meta = list(
    study_id = "park_oh_2025",
    n_studies = nrow(s_df),
    n_occ_cells = nrow(o_df),
    n_white_cells = nrow(w_df),
    n_black_cells = nrow(b_df)
  ),
  models = models,
  metaregs = metaregs,
  study_level_rows = study_rows
)

writeLines(toJSON(out, auto_unbox = TRUE, pretty = TRUE, digits = 8), out_json)

cat(sprintf("Park & Oh (2025) replication complete: %d U.S. studies, %d occupation cells\n", nrow(s_df), nrow(o_df)))
cat(sprintf("  Study-level REML K&H log-RR (F/M): %.4f (SE %.4f, p=%.4f), RR_F/M=%.3f [DR_M/F=%.3f]\n",
            models$studylevel_all_37$est_fm, models$studylevel_all_37$se, models$studylevel_all_37$pval,
            models$studylevel_all_37$ratio_fm, models$studylevel_all_37$dr_mf_orig))
cat(sprintf("  Occ-level REML K&H log-RR (F/M):   %.4f (SE %.4f, p=%.4f)\n",
            models$occlevel_all_85$est_fm, models$occlevel_all_85$se, models$occlevel_all_85$pval))
cat(sprintf("    Male-dom (<33.3%% F):             %.4f (SE %.4f, k=%d)\n",
            models$occlevel_male_dom$est_fm, models$occlevel_male_dom$se, models$occlevel_male_dom$k))
cat(sprintf("    Balanced (33.3-66.7%% F):         %.4f (SE %.4f, k=%d)\n",
            models$occlevel_balanced$est_fm, models$occlevel_balanced$se, models$occlevel_balanced$k))
cat(sprintf("    Female-dom (>66.7%% F):           %.4f (SE %.4f, k=%d)\n",
            models$occlevel_female_dom$est_fm, models$occlevel_female_dom$se, models$occlevel_female_dom$k))
cat(sprintf("  Female-share meta-reg slope (0->1): %+.4f (SE %.4f, p=%.4f)\n",
            metaregs$female_share_slope_all$est_fm, metaregs$female_share_slope_all$se, metaregs$female_share_slope_all$pval))
cat(sprintf("    White applicants slope:           %+.4f (SE %.4f, p=%.4f)\n",
            metaregs$female_share_slope_white$est_fm, metaregs$female_share_slope_white$se, metaregs$female_share_slope_white$pval))
cat(sprintf("    Black applicants slope:           %+.4f (SE %.4f, p=%.4f)\n",
            metaregs$female_share_slope_black$est_fm, metaregs$female_share_slope_black$se, metaregs$female_share_slope_black$pval))
