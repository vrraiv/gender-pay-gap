# Bruns (2019 *AEJ: Applied*) – AKM First-Stage Specification Audit

Benjamin Bruns (2019, *American Economic Journal: Applied Economics* 11(2): 74–113) estimates two-way worker and establishment fixed-effect models on West German administrative social-security records from 1980 to 2008. Because the underlying IAB social-security microdata require scientific-use authorization (`tier3_code_audit_restricted_data`), we audit the deposited Stata scripts directly from `113713-V1.zip` (`E113713`).

## First-stage AKM conditioning tier

In `08_estimate_akms.do`, Bruns estimates separate gender-by-interval AKM models on full-time workers aged 20 to 60 via Amine Ouazad's `a2reg` routine:

```stata
a2reg ln_impwage _Ieduc* _Iyear* _IeduXyea* _IeduXage* age2 age3, ///
    individual(persnr) unit(betnr) indeffect(peff) uniteffect(feff) resid(xb)
```

Even though the estimation script loads both an occupational pink-collar indicator (`pink`) and cumulative job tenure (`tenure`) from the dual-sample extract, neither occupation nor tenure enters the first-stage AKM regression. Instead, `a2reg` absorbs only education indicators, calendar-year fixed effects, education-by-year interactions, and education-interacted quadratic and cubic age polynomials centered at age 40.

That specification places Bruns (2019) in `Tier 2` alongside Card, Cardoso, and Kline (2016 *QJE*). Keeping occupational sorting and firm tenure out of the first-stage covariate vector $X_{it}\beta$ ensures that the extracted establishment premium $\psi_{J(i,t)}$ captures the full between-workplace pay differential. It does not strip out pay variation tied to endogenous occupational rank or firm-specific tenure.

## Second-stage Gelbach channel accounting

In `23_gelbach.do`, Bruns applies Jonah Gelbach's (2016 *JOLE*) exact omitted-variable decomposition (`b1x2`) across industry (`w73`) and occupation (`beruf`) covariates to decompose changes in the estimated establishment fixed effect (`feff`) across intervals. Because occupation and industry enter only in the second-stage decomposition of an already estimated `Tier 2` establishment effect $\hat{\psi}_j$, this two-step procedure avoids contaminating the first-stage worker fixed effects $\hat{\alpha}_i$ with coincident job-cell colliders. That stands in contrast to first-stage specifications such as Morchio and Moser (2026), which absorb six-digit occupation, contractual hours, tenure, and actual cumulative experience directly inside the AKM estimation equation (`Tier 4`).
