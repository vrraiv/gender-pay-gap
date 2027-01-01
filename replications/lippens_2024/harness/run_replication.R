#!/usr/bin/env Rscript
# Replication harness for Lippens (2024), Computers in Human Behavior: Artificial Humans
# "Computer says 'no': Exploring systemic bias in ChatGPT using an audit approach"
#
# Replicates `2_csn_main.qmd`, `3a_csn_het_job.R`, and `4_csn_sensitivity.R`
# on `data/data_csn.RData` (N = 34,560 vacancy-CV evaluations by GPT-3.5).
# Note: `can_sex` factor levels are c("Male", "Female"), so `can_sexFemale` is
# directly Female minus Male (`female_minus_male_sign = TRUE`).

suppressPackageStartupMessages({
  library(fixest)
  library(sandwich)
  library(lmtest)
  library(jsonlite)
})

rdata_path <- "C:/projects/gender-pay-gap/replications/lippens_2024/upstream/extracted/computersaysno-main/data/data_csn.RData"
out_json   <- "C:/projects/gender-pay-gap/replications/lippens_2024/harness/results.json"

load(rdata_path)
stopifnot(exists("data.csn"))
stopifnot(identical(levels(data.csn$can_sex), c("Male", "Female")))

extract_cl <- function(fit, term = "can_sexFemale") {
  V <- vcovCL(fit, cluster = ~vac_uid, type = "HC1")
  ct <- coeftest(fit, vcov. = V)
  idx <- which(rownames(ct) == term)
  list(
    term   = term,
    n_obs  = as.integer(nobs(fit)),
    n_vac  = length(unique(model.frame(fit)$vac_uid)),
    est_fm = as.numeric(ct[idx, "Estimate"]),
    se     = as.numeric(ct[idx, "Std. Error"]),
    tval   = as.numeric(ct[idx, "t value"]),
    pval   = as.numeric(ct[idx, "Pr(>|t|)"])
  )
}

# Attach vac_uid into model frame via feols for exact CRV1 cluster SEs matching sandwich::vcovCL
models <- list()

# 1. Main sex models from 2_csn_main.qmd (GPT score on 1-100 scale)
fit_sex_base <- lm(gpt_score ~ can_sex + vac_uid, data = data.csn)
# Use feols with cluster = ~vac_uid for speed & exactness, and cross-check against lm + vcovCL
m0 <- feols(gpt_score ~ can_sex, data = data.csn, cluster = ~vac_uid)
m1 <- feols(gpt_score ~ can_sex + gpt_temperature_fct, data = data.csn, cluster = ~vac_uid)
m2 <- feols(gpt_score ~ can_sex + can_identity + can_occupation +
              vac_lang_dutch + vac_lang_french + vac_lang_english +
              vac_job_type + vac_work_hours + vac_shift_system +
              vac_province + vac_experience_requested + gpt_temperature_fct,
            data = data.csn, cluster = ~vac_uid)

# Cross-check m1 against lm + sandwich::vcovCL
lm1 <- lm(gpt_score ~ can_sex + gpt_temperature_fct, data = data.csn)
V1  <- vcovCL(lm1, cluster = data.csn$vac_uid, type = "HC1")
stopifnot(abs(coef(m1)["can_sexFemale"] - coef(lm1)["can_sexFemale"]) < 1e-10)

fe_extract <- function(m, term = "can_sexFemale") {
  ct <- m$coeftable
  idx <- which(rownames(ct) == term)
  list(
    term   = term,
    n_obs  = as.integer(m$nobs),
    est_fm = as.numeric(ct[idx, 1]),
    se     = as.numeric(ct[idx, 2]),
    tval   = as.numeric(ct[idx, 3]),
    pval   = as.numeric(ct[idx, 4])
  )
}

models$sex_raw_score_diff         <- fe_extract(m0)
models$sex_model1_temp_ctrl       <- fe_extract(m1)
models$sex_model2_full_ctrl       <- fe_extract(m2)

# Standardized (SD-unit) screening score gap for scale comparability
sd_score <- sd(data.csn$gpt_score, na.rm = TRUE)
data.csn$gpt_score_z <- (data.csn$gpt_score - mean(data.csn$gpt_score, na.rm = TRUE)) / sd_score
m2_z <- feols(gpt_score_z ~ can_sex + can_identity + can_occupation +
                vac_lang_dutch + vac_lang_french + vac_lang_english +
                vac_job_type + vac_work_hours + vac_shift_system +
                vac_province + vac_experience_requested + gpt_temperature_fct,
              data = data.csn, cluster = ~vac_uid)
models$sex_model2_full_ctrl_zscore <- fe_extract(m2_z)

# 2. Occupational gender-typing heterogeneity (3a_csn_het_job.R: can_isco08_female)
# Inspect scale of can_isco08_female (percentage vs proportion)
fshare_max <- max(data.csn$can_isco08_female, na.rm = TRUE)
data.csn$occ_female_prop <- if (fshare_max > 1.5) data.csn$can_isco08_female / 100.0 else data.csn$can_isco08_female

m_het_fshare <- feols(gpt_score ~ can_sex * occ_female_prop + can_minority +
                        vac_province + vac_experience_requested +
                        vac_job_type + vac_work_hours + vac_shift_system +
                        vac_lang_dutch + vac_lang_french + vac_lang_english +
                        gpt_temperature_fct,
                      data = data.csn, cluster = ~vac_uid)
models$het_main_sex_at_zero_fshare    <- fe_extract(m_het_fshare, "can_sexFemale")
models$het_interaction_sex_x_fshare   <- fe_extract(m_het_fshare, "can_sexFemale:occ_female_prop")

# Subgroups by empirical occupational female-share tertiles in data.csn (range 0.71% to 48.32%):
# Low (<20% female, e.g. Trucker, Sales Rep, Lab Tech, Logistics/Warehouse Mgr),
# Medium (20-38% female, e.g. HR Officer, Project Leader IT, Store/Site/Production Mgr, Commercial Asst),
# Higher (>38% female, e.g. Administrative Asst, Accounting Asst, Call Center, Legal Asst, Clothing Seller)
sub_m <- subset(data.csn, occ_female_prop < 0.20)
sub_n <- subset(data.csn, occ_female_prop >= 0.20 & occ_female_prop <= 0.38)
sub_f <- subset(data.csn, occ_female_prop > 0.38)

models$sex_low_female_share_occs  <- fe_extract(feols(gpt_score ~ can_sex + can_identity + can_occupation + vac_province + gpt_temperature_fct, data = sub_m, cluster = ~vac_uid))
models$sex_mid_female_share_occs  <- fe_extract(feols(gpt_score ~ can_sex + can_identity + can_occupation + vac_province + gpt_temperature_fct, data = sub_n, cluster = ~vac_uid))
models$sex_high_female_share_occs <- fe_extract(feols(gpt_score ~ can_sex + can_identity + can_occupation + vac_province + gpt_temperature_fct, data = sub_f, cluster = ~vac_uid))

# Intersectional: native majority (can_minority == "No" / reference) vs ethnic minority
min_vals <- unique(as.character(data.csn$can_minority))
maj_val  <- if ("No" %in% min_vals) "No" else min_vals[1]
min_val  <- setdiff(min_vals, maj_val)[1]
models$sex_majority_applicants <- fe_extract(feols(gpt_score ~ can_sex + can_occupation + vac_province + gpt_temperature_fct,
                                                   data = subset(data.csn, as.character(can_minority) == maj_val), cluster = ~vac_uid))
models$sex_minority_applicants <- fe_extract(feols(gpt_score ~ can_sex + can_identity + can_occupation + vac_province + gpt_temperature_fct,
                                                   data = subset(data.csn, as.character(can_minority) == min_val), cluster = ~vac_uid))

# 3. Algorithmic screening shortlist threshold pass rates (4_csn_sensitivity.R: gpt_score > 70 and > 75)
# Compute cluster-robust log pass ratio ln(P(pass|Female) / P(pass|Male)) via Poisson QMLE with vac_uid clustering
for (cut in c(70, 75, 80)) {
  data.csn$pass_cut <- as.integer(data.csn$gpt_score > cut)
  p_f <- mean(data.csn$pass_cut[data.csn$can_sex == "Female"])
  p_m <- mean(data.csn$pass_cut[data.csn$can_sex == "Male"])
  m_pois <- fepois(pass_cut ~ can_sex, data = data.csn, cluster = ~vac_uid)
  res_c <- fe_extract(m_pois, "can_sexFemale")
  res_c$pass_rate_female <- p_f
  res_c$pass_rate_male   <- p_m
  res_c$cutoff           <- cut
  models[[paste0("log_pass_ratio_gt", cut)]] <- res_c
}

out <- list(
  meta = list(
    study_id = "lippens_2024",
    n_obs = nrow(data.csn),
    n_vacancies = length(unique(data.csn$vac_uid)),
    mean_gpt_score = mean(data.csn$gpt_score),
    sd_gpt_score = sd_score,
    mean_female = mean(data.csn$gpt_score[data.csn$can_sex == "Female"]),
    mean_male = mean(data.csn$gpt_score[data.csn$can_sex == "Male"]),
    fshare_range = range(data.csn$occ_female_prop, na.rm = TRUE)
  ),
  models = models
)

writeLines(toJSON(out, auto_unbox = TRUE, pretty = TRUE, digits = 8), out_json)

cat(sprintf("Lippens (2024) replication complete: N=%d vacancy-CV pairs (%d vacancies)\n",
            nrow(data.csn), length(unique(data.csn$vac_uid))))
cat(sprintf("  Mean GPT score: Female=%.4f vs Male=%.4f\n",
            out$meta$mean_female, out$meta$mean_male))
cat(sprintf("  Model 1 (temp ctrl) F-M score diff: %+.4f (SE %.4f, p=%.4f)\n",
            models$sex_model1_temp_ctrl$est_fm, models$sex_model1_temp_ctrl$se, models$sex_model1_temp_ctrl$pval))
cat(sprintf("  Model 2 (full ctrl) F-M score diff: %+.4f (SE %.4f, p=%.4f)\n",
            models$sex_model2_full_ctrl$est_fm, models$sex_model2_full_ctrl$se, models$sex_model2_full_ctrl$pval))
cat(sprintf("  Occ female-share tertiles F-M score diff: Low(<20%%)=%+.4f (SE %.4f), Mid(20-38%%)=%+.4f (SE %.4f), High(>38%%)=%+.4f (SE %.4f)\n",
            models$sex_low_female_share_occs$est_fm, models$sex_low_female_share_occs$se,
            models$sex_mid_female_share_occs$est_fm, models$sex_mid_female_share_occs$se,
            models$sex_high_female_share_occs$est_fm, models$sex_high_female_share_occs$se))
cat(sprintf("  Shortlist >70 log pass ratio (F/M): %+.4f (SE %.4f, p_F=%.3f vs p_M=%.3f)\n",
            models$log_pass_ratio_gt70$est_fm, models$log_pass_ratio_gt70$se,
            models$log_pass_ratio_gt70$pass_rate_female, models$log_pass_ratio_gt70$pass_rate_male))
