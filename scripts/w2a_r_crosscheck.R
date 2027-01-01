# SPDX-License-Identifier: MIT
# R 4.5.1 (`haven` + `fixest`) cross-validation of Python `pyfixest` Wave 2A U.S. replications.

suppressPackageStartupMessages({
  library(haven)
  library(fixest)
})

cat("=== R 4.5.1 Cross-Validation (haven + fixest) ===\n")
cat("R version:", R.version.string, "\n")

# 1. Baltagi & Ghosh (2017) / FFL (2009): March CPS 1973, 1989, 2005 Full-Time Gender Wage Gaps
bg_dir <- "replications/baltagi_ghosh_2017/upstream/extracted"
for (yr in c(1973, 1989, 2005)) {
  df_f <- read_dta(file.path(bg_dir, sprintf("Year%d_Female.dta", yr)))
  df_m <- read_dta(file.path(bg_dir, sprintf("Year%d_Male.dta", yr)))
  df_f$female <- 1
  df_m$female <- 0
  pooled <- rbind(df_f, df_m)
  pooled <- pooled[pooled$regweight > 0, ]

  m_raw <- feols(rlnhrwage ~ female, data = pooled, weights = ~regweight, vcov = "hetero")
  m_adj <- feols(
    rlnhrwage ~ female + HS_drop + col_dop + col_grad + post_col +
      exp1 + exp2 + exp3 + exp4 + black + other +
      HS_drop_exp1 + col_dop_exp1 + col_grad_exp1 + post_col_exp1,
    data = pooled, weights = ~regweight, vcov = "hetero"
  )
  cat(sprintf(
    "[R fixest | Baltagi-Ghosh %d] N=%d | Raw=%.6f (SE=%.6f) | HumCap=%.6f (SE=%.6f)\n",
    yr, nobs(m_raw),
    coef(m_raw)[["female"]], se(m_raw)[["female"]],
    coef(m_adj)[["female"]], se(m_adj)[["female"]]
  ))
}

# 2. Wasserman (2023, REStud): CPS Monthly Physicians (1989-2014)
was_dir <- "replications/wasserman_2023_restud/upstream/extracted/replication-files-tosubmit/dta"
d94 <- read_dta(file.path(was_dir, "cps9414.dta"))
d89 <- read_dta(file.path(was_dir, "cps8993-doc.dta"))
keep <- c("year", "age", "female", "hrs1", "wgt", "doc", "hosp", "res")
cps_doc <- rbind(d94[, keep], d89[, keep])
cps_doc <- cps_doc[!is.na(cps_doc$wgt) & cps_doc$wgt > 0 & !is.na(cps_doc$hrs1) & cps_doc$hrs1 > 0, ]
cps_doc$year <- ifelse(cps_doc$year < 100, cps_doc$year + 1900, cps_doc$year)
cps_doc$res <- ifelse(cps_doc$age >= 35, 0, cps_doc$res)
cps_doc$post <- as.integer(cps_doc$year >= 2003)
cps_doc$post_female <- cps_doc$post * cps_doc$female
cps_doc$ln_hrs1 <- log(cps_doc$hrs1)

res_only <- cps_doc[cps_doc$res == 1, ]
m_res_hrs <- feols(hrs1 ~ post, data = res_only, weights = ~wgt, vcov = "hetero")
m_res_did <- feols(ln_hrs1 ~ post + female + post_female, data = res_only, weights = ~wgt, vcov = "hetero")
cat(sprintf(
  "[R fixest | Wasserman CPS Residents] N=%d | Post2003_hrs=%.4f (SE=%.4f) | ln_hrs_PostxFemale=%.6f (SE=%.6f)\n",
  nobs(m_res_hrs),
  coef(m_res_hrs)[["post"]], se(m_res_hrs)[["post"]],
  coef(m_res_did)[["post_female"]], se(m_res_did)[["post_female"]]
))

# 3. CPS MORG 2023 Benchmark Wave Cross-Check
m23 <- read_dta("data/raw/cps_morg/morg2023.dta")
g92_map <- c(
  `31` = 0.0, `32` = 2.5, `33` = 5.5, `34` = 7.5, `35` = 9.0, `36` = 10.0,
  `37` = 11.0, `38` = 11.5, `39` = 12.0, `40` = 13.0, `41` = 14.0, `42` = 14.0,
  `43` = 16.0, `44` = 18.0, `45` = 20.0, `46` = 20.0
)
wh <- ifelse(m23$uhourse >= 1 & m23$uhourse <= 98, m23$uhourse,
             ifelse(m23$hourslw >= 1 & m23$hourslw <= 98, m23$hourslw, NA))
ew_tc <- ifelse(m23$earnwke >= 2884, m23$earnwke * 1.4, m23$earnwke)
hrw <- ifelse(!is.na(m23$paidhre) & m23$paidhre == 1 & !is.na(m23$earnhre) & m23$earnhre > 0,
              m23$earnhre / 100.0, ew_tc / wh)
ratio79 <- 128.000 / 37.251
ed_yr <- g92_map[as.character(m23$grade92)]
keep23 <- (!is.na(m23$age) & m23$age >= 25 & m23$age <= 64 &
           m23$sex %in% c(1, 2) &
           !is.na(m23$class94) & m23$class94 %in% 1:5 &
           !is.na(m23$occ18) & m23$occ18 < 9800 &
           !is.na(m23$ind17) & !is.na(m23$docc00) & !is.na(m23$dind02) &
           !is.na(m23$earnwt) & m23$earnwt > 0 &
           !is.na(wh) & wh >= 1 &
           !is.na(hrw) & hrw >= 1.0 * ratio79 & hrw <= 100.0 * ratio79 &
           !is.na(ed_yr) & !is.na(m23$marital) & !is.na(m23$stfips) &
           !is.na(m23$unionmme) & m23$unionmme %in% c(1, 2))
s23 <- m23[keep23, ]
s23$ln_hrwage <- log(hrw[keep23])
s23$female <- as.integer(s23$sex == 2)
m23_raw <- feols(ln_hrwage ~ female, data = s23, weights = ~earnwt, vcov = "hetero")
cat(sprintf(
  "[R fixest | CPS MORG 2023 Step 1] N=%d | Raw=%.6f (SE=%.6f)\n",
  nobs(m23_raw), coef(m23_raw)[["female"]], se(m23_raw)[["female"]]
))
