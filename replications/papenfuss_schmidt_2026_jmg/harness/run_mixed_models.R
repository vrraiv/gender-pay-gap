# R 4.5.1 multilevel mixed-effects verification for Papenfuss & Schmidt (2026, JMG)
# Replicates Table 3 (Models 2-5) and Table 4 (Models 7-9) of 03_Code/03_analysis_code.do

suppressPackageStartupMessages({
  library(readxl)
  library(nlme)
  library(fixest)
})

args <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args, value = TRUE)
script_dir <- dirname(normalizePath(sub("^--file=", "", file_arg)))
root_dir <- normalizePath(file.path(script_dir, "..", "..", ".."))
xlsx_path <- file.path(
  root_dir, "replications", "papenfuss_schmidt_2026_jmg",
  "upstream", "extracted", "01_Data", "01a_analysis_dataset.xlsx"
)

raw <- as.data.frame(read_excel(xlsx_path))

# Clean column names matching Stata truncation in 03_analysis_code.do
clean_name <- function(x) {
  x <- gsub("[^A-Za-z0-9]", "", x)
  x
}
names(raw) <- sapply(names(raw), clean_name)

# Map exact variable names
df <- data.frame(
  city_id = as.factor(raw$CityID),
  goe_id = as.factor(raw$GovernmentownedenterpriseID),
  year = as.factor(raw$Year),
  year_num = as.integer(raw$Year),
  ed_id = as.factor(raw$ExecutivedirectorID),
  pos_id = as.factor(raw$ManagementPositionID),
  pay_eur = as.numeric(raw$Executivedirectorpaylevelineuros),
  log_pay = as.numeric(raw$Executivedirectorpaylevellogarithm),
  female_ed = as.numeric(raw$Femaleexecutivedirector),
  age = as.numeric(raw$Executivedirectorageinyears),
  age_sq = as.numeric(raw$Executivedirectoragesquared),
  tenure = as.numeric(raw$Executivedirectortenureinyears),
  internal = as.numeric(raw$Executivedirectorinternal),
  phd = as.numeric(raw$Executivedirectordoctoraldegree),
  politic = as.numeric(raw$Executivedirectorpoliticization),
  ceo = as.numeric(raw$Chiefexecutiveofficer),
  market_goe = as.numeric(raw$Marketproducinggovernmentownedenterprise),
  city_share = as.numeric(raw$Cityownershipsharesin),
  priv_share = as.numeric(raw$Privateshareholder),
  ind_share = as.numeric(raw$Indirectsharehoding),
  pub_legal = as.numeric(raw$Publiclegalform),
  log_assets = as.numeric(raw$Balancesheettotallogarithm),
  industry = as.factor(raw$Publicserviceindustries),
  female_chair = as.numeric(raw$Femaleboardchair),
  pay_dev = as.numeric(raw$OverallEDpaydevelopment),
  turnover = as.numeric(raw$Turnover),
  m_succ_m_pred = as.numeric(raw$Malesuccessormalepredecessor),
  f_succ_m_pred = as.numeric(raw$Femalesuccessormalepredecessor),
  m_succ_f_pred = as.numeric(raw$Malesuccessorfemalepredecessor),
  f_succ_f_pred = as.numeric(raw$Femalesuccessorfemalepredecessor),
  age_diff = as.numeric(raw$AgedifferencebetweenEDsuccessorpredecessor),
  phd_diff = as.numeric(raw$DoctoraldegreedifferencebetweenEDsuccessorpredecessor),
  pol_diff = as.numeric(raw$PoliticizationdifferencebetweenEDsuccessorpredecessor)
)

extract_lme_term <- function(fit, term) {
  tt <- summary(fit)$tTable
  list(coef = unname(tt[term, "Value"]), se = unname(tt[term, "Std.Error"]), n = nrow(fit$data))
}

# Multilevel mixed models (ML estimation matching Stata `mixed`)
d2 <- na.omit(df[, c("log_pay", "female_ed", "year", "city_id", "goe_id", "ed_id")])
m2 <- lme(log_pay ~ female_ed + year + city_id, random = ~ 1 | goe_id / ed_id, data = d2, method = "ML")

d3 <- na.omit(df[, c("log_pay", "female_ed", "age", "age_sq", "tenure", "internal", "phd", "politic", "ceo", "year", "city_id", "goe_id", "ed_id")])
m3 <- lme(log_pay ~ female_ed + age + age_sq + tenure + internal + phd + politic + ceo + year + city_id,
          random = ~ 1 | goe_id / ed_id, data = d3, method = "ML")

d4 <- na.omit(df[, c("log_pay", "female_ed", "female_chair", "age", "age_sq", "tenure", "internal", "phd", "politic", "ceo",
                     "market_goe", "city_share", "priv_share", "ind_share", "pub_legal", "log_assets", "industry",
                     "year", "city_id", "goe_id", "ed_id")])
m4 <- lme(log_pay ~ female_ed + female_chair + age + age_sq + tenure + internal + phd + politic + ceo +
            market_goe + city_share + priv_share + ind_share + pub_legal + log_assets + industry + year + city_id,
          random = ~ 1 | goe_id / ed_id, data = d4, method = "ML")

m5 <- lme(log_pay ~ female_ed * female_chair + age + age_sq + tenure + internal + phd + politic + ceo +
            market_goe + city_share + priv_share + ind_share + pub_legal + log_assets + industry + year + city_id,
          random = ~ 1 | goe_id / ed_id, data = d4, method = "ML")

# Turnover pay development Model 9
d9 <- na.omit(df[, c("pay_dev", "m_succ_m_pred", "f_succ_m_pred", "m_succ_f_pred", "f_succ_f_pred",
                     "female_chair", "age_diff", "tenure", "internal", "phd_diff", "pol_diff", "ceo",
                     "market_goe", "city_share", "priv_share", "ind_share", "pub_legal", "log_assets", "industry",
                     "year", "city_id", "goe_id", "pos_id")])
m9 <- lme(pay_dev ~ m_succ_m_pred + f_succ_m_pred + m_succ_f_pred + f_succ_f_pred +
            female_chair + age_diff + tenure + internal + phd_diff + pol_diff + ceo +
            market_goe + city_share + priv_share + ind_share + pub_legal + log_assets + industry + year + city_id,
          random = ~ 1 | goe_id / pos_id, data = d9, method = "ML")

out <- list(
  r_lme_model2 = extract_lme_term(m2, "female_ed"),
  r_lme_model3 = extract_lme_term(m3, "female_ed"),
  r_lme_model4 = extract_lme_term(m4, "female_ed"),
  r_lme_model5_male_chair = extract_lme_term(m5, "female_ed"),
  r_lme_model5_interaction = extract_lme_term(m5, "female_ed:female_chair"),
  r_lme_model9_f_succ_m_pred = extract_lme_term(m9, "f_succ_m_pred"),
  r_lme_model9_m_succ_f_pred = extract_lme_term(m9, "m_succ_f_pred")
)

out_json_path <- file.path(script_dir, "r_mixed_results.json")
# Write simple JSON using base R
to_json_kv <- function(lst) {
  items <- sapply(names(lst), function(k) {
    v <- lst[[k]]
    sprintf('  "%s": {"coef": %.6f, "se": %.6f, "n": %d}', k, v$coef, v$se, v$n)
  })
  paste0("{\n", paste(items, collapse = ",\n"), "\n}\n")
}
writeLines(to_json_kv(out), out_json_path)
cat("Saved R multilevel lme results to", out_json_path, "\n")
