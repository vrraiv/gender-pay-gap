# SPDX-License-Identifier: MIT
# Stata-free R (fixest + data.table + haven + readxl) replication engine for
# Cullen & Pakzad-Hurson (2023, Econometrica), "Equilibrium Effects of Pay Transparency"

suppressPackageStartupMessages({
  library(data.table)
  library(fixest)
  library(haven)
  library(readxl)
  library(jsonlite)
})

setFixest_nthreads(0)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("Usage: Rscript estimate_cph.R <replication_files_dir> <out_json_path>")
}
ext_dir <- args[1]
out_json <- args[2]

# 1. Union coverage from CPS (build/build_union_dataset.do)
cps <- as.data.table(read_dta(
  file.path(ext_dir, "raw_data/cps_00020.dta"),
  col_select = c("year", "age", "occ1990", "classwkr", "earnwt", "union")
))
cps <- cps[age >= 25 & age <= 54 & union != 0 & earnwt != 0 & classwkr %in% c(21, 22, 23)]
cps[, union_covered := as.numeric(union %in% c(2, 3))]
union_cov <- cps[!is.na(occ1990) & !is.na(year), .(
  union_cellsize = .N,
  share_union_covered = sum(union_covered * earnwt) / sum(earnwt)
), by = .(occ1990, year)]
med_u <- median(union_cov$share_union_covered, na.rm = TRUE)
union_cov[, above_union_cov := as.integer(share_union_covered >= med_u)]
rm(cps)

# 2. State ROWTT enactment years (states with transparency laws_12-8-2020.xlsx)
state_map <- data.table(
  pwstate2 = c(17L, 23L, 50L, 34L, 27L, 33L, 11L, 9L, 6L, 41L, 36L, 10L, 24L),
  ROWTT_event_year = c(2004L, 2009L, 2013L, 2013L, 2014L, 2015L, 2015L, 2015L, 2016L, 2016L, 2016L, 2016L, 2016L)
)

# 3. Read ACS microdata using select (column subsetting on 610 MB CSV)
cols_needed <- c("year", "region", "statefip", "perwt", "sex", "age", "marst", "race",
                 "educ", "educd", "empstat", "classwkrd", "occ1990", "occsoc", "indnaics",
                 "wkswork2", "uhrswork", "incwage", "pwstate2")
acs <- fread(
  file.path(ext_dir, "raw_data/usa_00007.csv"),
  select = cols_needed,
  colClasses = list(character = c("occsoc", "indnaics"))
)
n_raw_acs <- nrow(acs)

acs[, perwt := as.numeric(perwt)]
acs <- acs[pwstate2 <= 56L]
acs[pwstate2 == 0L, pwstate2 := statefip]

reg_lu <- unique(acs[, .(pwstate2 = statefip, work_region = region)])
reg_lu <- reg_lu[!duplicated(pwstate2)]
reg_lu[, work_region_agg := floor(work_region / 10L)]

acs[uhrswork %in% c(0L, 99L), uhrswork := NA_integer_]
acs[wkswork2 == 0L, wkswork2 := NA_integer_]
acs[incwage %in% c(999998L, 999999L), incwage := NA_integer_]
acs[, ln_incwage := ifelse(!is.na(incwage) & incwage > 0, log(as.numeric(incwage)), NA_real_)]

w_p1 <- function(x, w) {
  ok <- !is.na(x) & !is.na(w) & w > 0
  if (!any(ok)) return(NA_real_)
  xo <- x[ok]; wo <- w[ok]
  ord <- order(xo)
  xo <- xo[ord]; wo <- wo[ord]
  cw <- cumsum(wo) / sum(wo)
  xo[which(cw >= 0.01)[1]]
}
p1_dt <- acs[, .(p1 = w_p1(ln_incwage, perwt)), by = .(statefip, year)]
acs <- merge(acs, p1_dt, by = c("statefip", "year"), all.x = TRUE, sort = FALSE)
acs[!is.na(ln_incwage) & ln_incwage <= p1, ln_incwage := p1]

# prepare_data.ado: 13 treated states by place-of-work state pwstate2, prime-age 25-54, year <= 2016
acs <- acs[age >= 25L & age <= 54L & year <= 2016L & pwstate2 %in% state_map$pwstate2]
acs <- merge(acs, state_map[, .(pwstate2, cohort = ROWTT_event_year)], by = "pwstate2", all.x = TRUE, sort = FALSE)
acs <- merge(acs, reg_lu, by = "pwstate2", all.x = TRUE, sort = FALSE)
acs <- merge(acs, union_cov[, .(occ1990, year, share_union_covered, above_union_cov)],
             by = c("occ1990", "year"), all.x = TRUE, sort = FALSE)

acs[, ft_priv := NA_integer_]
acs[!is.na(wkswork2) & !is.na(uhrswork) & !is.na(classwkrd) & !is.na(empstat),
    ft_priv := as.integer(wkswork2 %in% c(5L, 6L) & uhrswork >= 35L & classwkrd %in% c(22L, 23L) & empstat == 1L)]
acs[!is.na(empstat) & empstat != 1L, ft_priv := 0L]

acs[, relative_time := year - cohort]
acs[relative_time <= -7L, relative_time := -8L]
acs[relative_time >= 4L, relative_time := 5L]
acs[, relative_time_to_absorb := relative_time * as.integer(cohort > 2013L) * as.integer(relative_time > 0L)]
acs[, synth_region := ifelse(work_region_agg == 2L, work_region_agg, work_region)]
acs[, male := as.integer(sex == 1L)]
acs[, female := as.integer(sex == 2L)]
acs[, low_union := ifelse(!is.na(above_union_cov), as.integer(above_union_cov == 0L), NA_integer_)]
acs[, soc3 := substr(trimws(occsoc), 1L, 3L)]
acs[, naics4 := substr(trimws(indnaics), 1L, 4L)]
acs[, age_sq := as.numeric(age)^2]

et_vals <- c(-8L, -6L, -5L, -4L, -3L, -2L, 0L, 1L, 2L, 3L, 5L)
for (k in et_vals) {
  vname <- if (k < 0) paste0("F", abs(k), "_t") else paste0("L", k, "_t")
  acs[, (vname) := as.numeric(relative_time == k)]
}

lincom_2way <- function(mod, weights_named) {
  V <- suppressWarnings(vcov(mod, cluster = ~pwstate2 + year,
                             ssc = ssc(K.fixef = "nonnested", cluster.adj = TRUE, cluster.df = "min")))
  b <- coef(mod)
  w <- rep(0, length(b)); names(w) <- names(b)
  present <- intersect(names(weights_named), names(b))
  w[present] <- weights_named[present]
  est <- sum(w * b)
  se <- sqrt(max(as.numeric(t(w) %*% V %*% w), 0))
  list(est = est, se = se, n = nobs(mod))
}

ft <- acs[empstat == 1L & ft_priv == 1L & !is.na(ln_incwage)]

ev_names <- c("F6_t","F5_t","F4_t","F3_t","F2_t","L0_t","L1_t","L2_t","L3_t","F8_t","L5_t")
ev_str <- paste(ev_names, collapse = " + ")
w_post_vec <- c(L0_t = 0.25, L1_t = 0.25, L2_t = 0.25, L3_t = 0.25)
w_att_vec <- c(L0_t = 0.25, L1_t = 0.25, L2_t = 0.25, L3_t = 0.25,
               F6_t = -0.2, F5_t = -0.2, F4_t = -0.2, F3_t = -0.2, F2_t = -0.2)

results <- list()
results$meta <- list(
  n_raw_acs = n_raw_acs,
  n_ft_priv_pwstate2 = nrow(ft),
  cps_union_cells = nrow(union_cov),
  cps_median_union_share = med_u
)

# 1. Table I Cols 1-5
m_t1_c1 <- feols(as.formula(paste0("ln_incwage ~ ", ev_str, " + age + age_sq | pwstate2 + male^work_region^naics4 + year^soc3 + year^naics4 + race^marst^sex + educd + relative_time_to_absorb")),
                 data = ft, weights = ~perwt, fixef.rm = "singleton")
results$tab1_col1_post <- lincom_2way(m_t1_c1, w_post_vec)
results$tab1_col1_att  <- lincom_2way(m_t1_c1, w_att_vec)

m_t1_c2 <- feols(as.formula(paste0("ln_incwage ~ ", ev_str, " + age + age_sq | pwstate2 + male^work_region^naics4 + year^soc3 + year^naics4 + race^marst^sex + educd")),
                 data = ft, weights = ~perwt, fixef.rm = "singleton")
results$tab1_col2_post <- lincom_2way(m_t1_c2, w_post_vec)
results$tab1_col2_att  <- lincom_2way(m_t1_c2, w_att_vec)

m_t1_c3 <- feols(as.formula(paste0("ln_incwage ~ ", ev_str, " + age + age_sq | pwstate2 + male^work_region^naics4 + year^soc3 + year^naics4 + race^marst^sex + educd + year^synth_region + relative_time_to_absorb")),
                 data = ft, weights = ~perwt, fixef.rm = "singleton")
results$tab1_col3_post <- lincom_2way(m_t1_c3, w_post_vec)

cw_dt <- ft[, .(educ_weights = sum(perwt)), by = .(relative_time, male, educ, pwstate2)]
tw_dt <- cw_dt[relative_time == -1L, .(male, educ, pwstate2, target_educ_weights = educ_weights)]
ft_rw <- merge(ft, cw_dt, by = c("relative_time", "male", "educ", "pwstate2"), all.x = TRUE, sort = FALSE)
ft_rw <- merge(ft_rw, tw_dt, by = c("male", "educ", "pwstate2"), all.x = TRUE, sort = FALSE)
ft_rw[, educ_reweight := perwt * target_educ_weights / educ_weights]
m_t1_c4 <- feols(as.formula(paste0("ln_incwage ~ ", ev_str, " + age + age_sq | pwstate2 + male^work_region^naics4 + year^soc3 + year^naics4 + race^marst^sex + educd + relative_time_to_absorb")),
                 data = ft_rw[!is.na(educ_reweight) & educ_reweight > 0], weights = ~educ_reweight, fixef.rm = "singleton")
results$tab1_col4_post <- lincom_2way(m_t1_c4, w_post_vec)
rm(ft_rw, cw_dt, tw_dt)

# Col 5: Sun & Abraham (2020) IW estimator matching lib/sun_abraham.ado + prepare_data.ado
ft_sa <- copy(ft)
ft_sa[, last_treated := as.integer(cohort >= 2016L)]
ft_sa[cohort <= 2000L, last_treated := 2L]
ft_sa[last_treated > 0L, cohort_sa := 5000L]
ft_sa[last_treated == 0L, cohort_sa := cohort]
ft_sa[, rt_sa := year - cohort]
ft_sa[rt_sa <= -7L, rt_sa := -8L]
ft_sa[rt_sa >= 4L, rt_sa := 5L]
ft_sa[last_treated > 0L, rt_sa := 5L]
m_t1_c5 <- feols(
  ln_incwage ~ sunab(cohort_sa, rt_sa, ref.c = 5000, ref.p = -1, no_agg = TRUE) + age + age_sq |
    pwstate2 + male^work_region^naics4 + year^soc3 + year^naics4 + race^marst^sex + educd + last_treated,
  data = ft_sa, weights = ~perwt, fixef.rm = "singleton"
)
# Compute Sun-Abraham balanced post-period IW average matching body_tables.do lines 486-530
coh_w <- ft_sa[cohort_sa < 5000L, .(w = sum(perwt)), by = .(cohort = cohort_sa)]
b_sa <- coef(m_t1_c5)
w_sa_post <- rep(0, length(b_sa)); names(w_sa_post) <- names(b_sa)
for (tt in 0:3) {
  el_cohs <- coh_w[cohort + tt >= 2000L & cohort + tt <= 2016L & cohort + 3L <= 2016L]
  tot_w <- sum(el_cohs$w)
  for (r_idx in seq_len(nrow(el_cohs))) {
    cc <- el_cohs$cohort[r_idx]
    ww <- el_cohs$w[r_idx] / tot_w
    # fixest sunab naming can put cohort_sa or rt_sa first depending on fixest version
    p1 <- paste0("rt_sa::", tt, ":cohort_sa::", cc, "$")
    p2 <- paste0("cohort_sa::", cc, ":rt_sa::", tt, "$")
    cand <- grep(paste0("(", p1, "|", p2, ")"), names(b_sa), value = TRUE)
    if (length(cand) == 1L) {
      w_sa_post[cand] <- w_sa_post[cand] + 0.25 * ww
    }
  }
}
results$tab1_col5_sa_post <- lincom_2way(m_t1_c5, w_sa_post[w_sa_post != 0])
rm(ft_sa)

# 2. Figure 5: Unionization Split
ft_u <- ft[!is.na(low_union)]
for (k in et_vals) {
  vname <- if (k < 0) paste0("F", abs(k), "_t") else paste0("L", k, "_t")
  ft_u[, (paste0("lu_", vname)) := low_union * get(vname)]
}
ev_u_str <- paste(c(ev_names, paste0("lu_", ev_names)), collapse = " + ")
m_fig5 <- feols(as.formula(paste0("ln_incwage ~ ", ev_u_str, " + age + age_sq | pwstate2 + male^work_region^naics4 + year^soc3 + year^naics4 + race^marst^sex + educd + low_union^relative_time_to_absorb + low_union^year")),
                data = ft_u, weights = ~perwt, fixef.rm = "singleton")
results$fig5_high_union_post <- lincom_2way(m_fig5, w_post_vec)
results$fig5_low_union_post  <- lincom_2way(m_fig5, c(w_post_vec, lu_L0_t = 0.25, lu_L1_t = 0.25, lu_L2_t = 0.25, lu_L3_t = 0.25))
results$fig5_low_minus_high_post <- lincom_2way(m_fig5, c(lu_L0_t = 0.25, lu_L1_t = 0.25, lu_L2_t = 0.25, lu_L3_t = 0.25))
rm(ft_u)

# 3. Gender-Specific ROWTT DiD (Supplement Fig D.5A Tier 4 vs Collider-Stripped Tier 2 & Tier 1)
for (k in et_vals) {
  vname <- if (k < 0) paste0("F", abs(k), "_t") else paste0("L", k, "_t")
  ft[, (paste0("fem_", vname)) := female * get(vname)]
}
ev_g_str <- paste(c(ev_names, paste0("fem_", ev_names)), collapse = " + ")
w_fem_post <- c(fem_L0_t = 0.25, fem_L1_t = 0.25, fem_L2_t = 0.25, fem_L3_t = 0.25)
w_fem_t3   <- c(fem_L3_t = 1.0)
w_fem_att  <- c(fem_L0_t = 0.25, fem_L1_t = 0.25, fem_L2_t = 0.25, fem_L3_t = 0.25,
                fem_F6_t = -0.2, fem_F5_t = -0.2, fem_F4_t = -0.2, fem_F3_t = -0.2, fem_F2_t = -0.2)

m_g_orig <- feols(as.formula(paste0("ln_incwage ~ ", ev_g_str, " + age + age_sq | pwstate2 + male^work_region^naics4 + year^soc3 + year^naics4 + race^marst^sex + educd + male^relative_time_to_absorb")),
                  data = ft, weights = ~perwt, fixef.rm = "singleton")
results$did_gender_t4_orig_male_post   <- lincom_2way(m_g_orig, w_post_vec)
results$did_gender_t4_orig_female_post <- lincom_2way(m_g_orig, c(w_post_vec, w_fem_post))
results$did_gender_t4_orig_gap_post    <- lincom_2way(m_g_orig, w_fem_post)
results$did_gender_t4_orig_gap_t3      <- lincom_2way(m_g_orig, w_fem_t3)
results$did_gender_t4_orig_gap_att     <- lincom_2way(m_g_orig, w_fem_att)

m_g_t4_ddd <- feols(as.formula(paste0("ln_incwage ~ ", ev_g_str, " + age + age_sq | pwstate2^sex + year^sex + male^work_region^naics4 + year^soc3 + year^naics4 + race^marst^sex + educd + male^relative_time_to_absorb")),
                    data = ft, weights = ~perwt, fixef.rm = "singleton")
results$did_gender_t4_ddd_gap_post <- lincom_2way(m_g_t4_ddd, w_fem_post)
results$did_gender_t4_ddd_gap_att  <- lincom_2way(m_g_t4_ddd, w_fem_att)

m_g_t2_ddd <- feols(as.formula(paste0("ln_incwage ~ ", ev_g_str, " + age + age_sq | pwstate2^sex + year^sex + educd^sex + race^sex + male^relative_time_to_absorb")),
                    data = ft, weights = ~perwt, fixef.rm = "singleton")
results$did_gender_t2_ddd_gap_post <- lincom_2way(m_g_t2_ddd, w_fem_post)
results$did_gender_t2_ddd_gap_att  <- lincom_2way(m_g_t2_ddd, w_fem_att)

m_g_t1_ddd <- feols(as.formula(paste0("ln_incwage ~ ", ev_g_str, " | pwstate2^sex + year^sex + male^relative_time_to_absorb")),
                    data = ft, weights = ~perwt, fixef.rm = "singleton")
results$did_gender_t1_ddd_gap_post <- lincom_2way(m_g_t1_ddd, w_fem_post)
results$did_gender_t1_ddd_gap_att  <- lincom_2way(m_g_t1_ddd, w_fem_att)

# 4. Cross-Sectional Gender Log Wage Gap Ladder (log_wage_gap)
# Panel A: Table I FT private-sector sample (N = 2,306,860)
m_gap_ft_t1 <- feols(ln_incwage ~ female | pwstate2 + year, data = ft, weights = ~perwt)
m_gap_ft_t2 <- feols(ln_incwage ~ female + age + age_sq | pwstate2 + year + educd + race, data = ft, weights = ~perwt)
m_gap_ft_t4 <- feols(ln_incwage ~ female + age + age_sq | pwstate2 + year^soc3 + year^naics4 + educd + race^marst, data = ft, weights = ~perwt)
ft_union_ok <- ft[!is.na(above_union_cov)]
m_gap_ft_t4u <- feols(ln_incwage ~ female + age + age_sq + share_union_covered | pwstate2 + year^soc3 + year^naics4 + educd + race^marst, data = ft_union_ok, weights = ~perwt)

results$gap_ft_tier1_no_demog      <- lincom_2way(m_gap_ft_t1, c(female = 1))
results$gap_ft_tier2_demog         <- lincom_2way(m_gap_ft_t2, c(female = 1))
results$gap_ft_tier4_occ_ind       <- lincom_2way(m_gap_ft_t4, c(female = 1))
results$gap_ft_tier4_occ_ind_union <- lincom_2way(m_gap_ft_t4u, c(female = 1))

# Panel B: All prime-age private-sector wage earners (unrestricted hours/weeks, exact identical N across Tiers 1-4)
priv_all <- acs[empstat == 1L & classwkrd %in% c(22L, 23L) & !is.na(ln_incwage) &
                !is.na(uhrswork) & !is.na(wkswork2) & !is.na(above_union_cov) &
                soc3 != "" & naics4 != ""]
m_all_t1 <- feols(ln_incwage ~ female | pwstate2 + year, data = priv_all, weights = ~perwt)
m_all_t2 <- feols(ln_incwage ~ female + age + age_sq | pwstate2 + year + educd + race, data = priv_all, weights = ~perwt)
m_all_t3 <- feols(ln_incwage ~ female + age + age_sq + uhrswork | pwstate2 + year + educd + race + wkswork2, data = priv_all, weights = ~perwt)
m_all_t4 <- feols(ln_incwage ~ female + age + age_sq + uhrswork + share_union_covered | pwstate2 + year^soc3 + year^naics4 + educd + race^marst + wkswork2, data = priv_all, weights = ~perwt)

results$gap_allpriv_tier1 <- lincom_2way(m_all_t1, c(female = 1))
results$gap_allpriv_tier2 <- lincom_2way(m_all_t2, c(female = 1))
results$gap_allpriv_tier3 <- lincom_2way(m_all_t3, c(female = 1))
results$gap_allpriv_tier4 <- lincom_2way(m_all_t4, c(female = 1))

# 5. Figure 6 Meta-Analysis (figures/figure_6_meta.R + Meta-analysis-numbers pulled-6.1.xlsx)
meta_df <- as.data.table(read_excel(file.path(ext_dir, "raw_data/Meta-analysis-numbers pulled-6.1.xlsx"), sheet = 1))
meta_sub <- meta_df[!is.na(`Men's wage effect`) & !is.na(`Men's wage SE`) &
                    !(`label 3` %in% c("Mas (2017)", "Cullen and Pakzad-Hurson (2021)")) &
                    !(Paper %in% c("Mas", "Cullen and Pakzad-Hurson", "Boheim and Gust"))]
meta_sub[, y := as.numeric(`Men's wage effect`)]
meta_sub[, se := as.numeric(`Men's wage SE`)]
meta_sub[, u := as.numeric(`Union/CBA rate`)]
w_fe <- 1 / (meta_sub$se^2)
fit_fe <- lm(y ~ u, data = meta_sub, weights = w_fe)
Q <- sum(w_fe * residuals(fit_fe)^2)
df_q <- nrow(meta_sub) - 2
tau2 <- max(0, (Q - df_q) / (sum(w_fe) - sum(w_fe^2) / sum(w_fe)))
w_re <- 1 / (meta_sub$se^2 + tau2)
X_m <- cbind(1, meta_sub$u)
V_beta <- solve(t(X_m) %*% diag(w_re) %*% X_m)
beta_re <- as.numeric(V_beta %*% t(X_m) %*% (w_re * meta_sub$y))
se_re <- sqrt(diag(V_beta))
results$fig6_metareg <- list(
  k_external_studies = nrow(meta_sub),
  intercept = beta_re[1],
  intercept_se = se_re[1],
  union_slope = beta_re[2],
  union_slope_se = se_re[2],
  tau2 = tau2
)

writeLines(toJSON(results, auto_unbox = TRUE, pretty = TRUE, digits = 8), out_json)
