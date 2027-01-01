
suppressPackageStartupMessages({
  library(fixest)
})

args <- commandArgs(trailingOnly = TRUE)
pkg_root <- args[1]
out_json <- args[2]

# 1. Load CPS 22-occupation workspace
e_cps <- new.env()
load(file.path(pkg_root, "EJ_replicate_model/Quantitative_Analysis/compute_emp_moments/.RData"), envir = e_cps)
data_cps <- as.data.frame(e_cps[["data_cps"]])
data_br  <- as.data.frame(e_cps[["data_br"]])

df <- merge(data_cps, data_br, by = "occ_22")
df <- df[!is.na(df$pesex) & !is.na(df$occ_22) & df$prernwa > 0 & df$pehrusl1 > 34 & df$prtage >= 18 & df$prtage <= 65, ]
df$female <- as.numeric(df$pesex == 2)
df$lprernwa <- log(df$prernwa)
df$lprernwa_ph <- log(df$prernwa / df$pehrusl1)
df$lpehrusl1 <- log(df$pehrusl1)
df$age2 <- df$prtage^2
df$age3 <- df$prtage^3
df$age4 <- df$prtage^4

sub_all <- df
sub_single_nokids <- df[!(df$pemaritl %in% c(1, 2)) & df$prnmchld < 1, ]
sub_married_kids  <- df[(df$pemaritl %in% c(1, 2)) & df$prnmchld > 0, ]

fit_cps_spec <- function(d, lhs_var, include_hours = TRUE) {
  rhs <- if (include_hours) {
    "female * br_w_s + lpehrusl1 + prtage + age2 + age3 + age4 | peeduca + ptdtrace + year"
  } else {
    "female * br_w_s + prtage + age2 + age3 + age4 | peeduca + ptdtrace + year"
  }
  fml <- as.formula(paste(lhs_var, "~", rhs))
  m_cl  <- feols(fml, data = d, weights = ~tubwgt, cluster = ~occ_22)
  m_iid <- feols(fml, data = d, weights = ~tubwgt, vcov = "iid")
  ct_cl  <- coeftable(m_cl)
  ct_iid <- coeftable(m_iid)
  list(
    n = nobs(m_cl),
    female_coef = unname(ct_cl["female", "Estimate"]),
    female_se_cluster = unname(ct_cl["female", "Std. Error"]),
    female_se_wls = unname(ct_iid["female", "Std. Error"]),
    br_coef = unname(ct_cl["br_w_s", "Estimate"]),
    br_se_cluster = unname(ct_cl["br_w_s", "Std. Error"]),
    inter_coef = unname(ct_cl["female:br_w_s", "Estimate"]),
    inter_se_cluster = unname(ct_cl["female:br_w_s", "Std. Error"]),
    inter_se_wls = unname(ct_iid["female:br_w_s", "Std. Error"])
  )
}

cps_results <- list(
  all_weekly = fit_cps_spec(sub_all, "lprernwa", TRUE),
  single_nokids_weekly = fit_cps_spec(sub_single_nokids, "lprernwa", TRUE),
  married_kids_weekly = fit_cps_spec(sub_married_kids, "lprernwa", TRUE),
  all_hourly = fit_cps_spec(sub_all, "lprernwa_ph", FALSE),
  single_nokids_hourly = fit_cps_spec(sub_single_nokids, "lprernwa_ph", FALSE),
  married_kids_hourly = fit_cps_spec(sub_married_kids, "lprernwa_ph", FALSE)
)

# 2. Re-run 22-occupation across vs within gender hourly wage gap decomposition
e_mod <- new.env()
load(file.path(pkg_root, "EJ_replicate_model/.RData"), envir = e_mod)
alpha_m <- e_mod[["alpha_m"]]
alpha_f <- e_mod[["alpha_f"]]
earnph_m <- e_mod[["earnph_male"]]
earnph_f <- e_mod[["earnph_female"]]
tot_m_over_f <- sum((alpha_m / sum(alpha_m)) * earnph_m) / sum((alpha_f / sum(alpha_f)) * earnph_f)
acr_m_over_f <- sum((alpha_m / sum(alpha_m)) * earnph_f) / sum((alpha_f / sum(alpha_f)) * earnph_f)
wit_m_over_f <- sum((alpha_m / sum(alpha_m)) * earnph_m) / sum((alpha_m / sum(alpha_m)) * earnph_f)

decomp <- list(
  total_female_minus_male = -log(tot_m_over_f),
  across_occ_female_minus_male = -log(acr_m_over_f),
  within_occ_female_minus_male = -log(wit_m_over_f),
  n_cps_full = nrow(df)
)

# 3. Re-run PSID child penalty regressions directly on clean_psid_data.csv
psid <- read.csv(file.path(pkg_root, "Raw_Data/psid/clean_psid_data.csv"))
hbr_occs <- c(13, 12, 40, 41, 43, 2, 3, 45, 49, 39, 33, 14, 18, 15, 81, 87, 89, 93, 95, 5)
lbr_occs <- c(98, 61, 62, 64, 70, 71, 74, 80, 83, 86, 88, 52, 58, 55, 53, 56, 59, 17, 34, 7, 54)

run_psid_group <- function(sub_df) {
  d_f <- sub_df[sub_df$sex == 1, ]
  reg <- lm(earnh ~ factor(year) + factor(age) + factor(period) - 1, data = d_f, weights = idweight)
  k <- length(coef(reg))
  idx <- (k - 4):k
  m_pre <- mean(d_f$earnh[d_f$period == 1], na.rm = TRUE)
  b_scaled <- unname(coef(reg)[idx] / m_pre)
  se_scaled <- unname(coef(summary(reg))[idx, "Std. Error"] / m_pre)
  list(
    n_obs = nobs(reg),
    mean_pre_earnh = m_pre,
    periods = 2:6,
    coef_scaled = b_scaled,
    se_scaled = se_scaled
  )
}

psid_results <- list(
  all_mothers = run_psid_group(psid),
  high_coord_mothers = run_psid_group(psid[psid$occ_1stkid %in% hbr_occs, ]),
  low_coord_mothers = run_psid_group(psid[psid$occ_1stkid %in% lbr_occs, ]),
  min_year = min(psid$year, na.rm = TRUE),
  max_year = max(psid$year, na.rm = TRUE)
)

# Write JSON manually via jsonlite or R base formatting
if (requireNamespace("jsonlite", quietly = TRUE)) {
  jsonlite::write_json(
    list(cps = cps_results, decomp = decomp, psid = psid_results),
    path = out_json,
    auto_unbox = TRUE,
    digits = 10,
    pretty = TRUE
  )
} else {
  stop("jsonlite package required")
}
