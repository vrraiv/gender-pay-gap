"""Core meta-analytic estimators: fixed effects, DerSimonian-Laird RE, and FAT-PET-PEESE."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy import stats


@dataclass(frozen=True)
class MetaSummary:
    """Pooled meta-analysis estimate and heterogeneity diagnostics."""

    k: int
    estimate: float
    std_error: float
    ci_low: float
    ci_high: float
    p_value: float
    tau2: float
    q_stat: float
    q_pvalue: float
    i2_pct: float


@dataclass(frozen=True)
class FatPetPeeseResult:
    """Publication-bias and precision-effect test results (Stanley & Doucouliagos)."""

    k: int
    n_clusters: int
    pet_intercept: float
    pet_se: float
    pet_pvalue: float
    fat_slope: float
    fat_se: float
    fat_pvalue: float
    peese_intercept: float
    peese_se: float
    peese_pvalue: float


def fixed_effects_meta(effects: ArrayLike, std_errors: ArrayLike) -> MetaSummary:
    """Inverse-variance fixed-effects meta-analysis."""
    y = np.asarray(effects, dtype=float)
    se = np.asarray(std_errors, dtype=float)
    if y.ndim != 1 or y.shape != se.shape or len(y) == 0:
        raise ValueError("effects and std_errors must be non-empty 1D arrays of equal length")
    if np.any(se <= 0):
        raise ValueError("std_errors must be strictly positive")

    w = 1.0 / (se**2)
    w_sum = float(np.sum(w))
    est = float(np.sum(w * y) / w_sum)
    est_se = float(np.sqrt(1.0 / w_sum))
    z = est / est_se
    pval = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    ci_low = est - 1.959963984540054 * est_se
    ci_high = est + 1.959963984540054 * est_se

    k = len(y)
    q_stat = float(np.sum(w * ((y - est) ** 2)))
    df = max(k - 1, 1)
    q_pval = float(1.0 - stats.chi2.cdf(q_stat, df)) if k > 1 else 1.0
    i2 = max(0.0, ((q_stat - (k - 1)) / q_stat) * 100.0) if (k > 1 and q_stat > 0) else 0.0

    return MetaSummary(
        k=k,
        estimate=est,
        std_error=est_se,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=pval,
        tau2=0.0,
        q_stat=q_stat,
        q_pvalue=q_pval,
        i2_pct=i2,
    )


def random_effects_dl(effects: ArrayLike, std_errors: ArrayLike) -> MetaSummary:
    """DerSimonian-Laird random-effects meta-analysis."""
    fe = fixed_effects_meta(effects, std_errors)
    y = np.asarray(effects, dtype=float)
    se = np.asarray(std_errors, dtype=float)
    k = len(y)
    if k == 1:
        return fe

    w = 1.0 / (se**2)
    w_sum = float(np.sum(w))
    c_denom = w_sum - float(np.sum(w**2)) / w_sum
    tau2 = max(0.0, (fe.q_stat - (k - 1)) / c_denom) if c_denom > 0 else 0.0

    w_re = 1.0 / (se**2 + tau2)
    w_re_sum = float(np.sum(w_re))
    est = float(np.sum(w_re * y) / w_re_sum)
    est_se = float(np.sqrt(1.0 / w_re_sum))
    z = est / est_se
    pval = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))

    return MetaSummary(
        k=k,
        estimate=est,
        std_error=est_se,
        ci_low=est - 1.959963984540054 * est_se,
        ci_high=est + 1.959963984540054 * est_se,
        p_value=pval,
        tau2=tau2,
        q_stat=fe.q_stat,
        q_pvalue=fe.q_pvalue,
        i2_pct=fe.i2_pct,
    )


def _wls_clustered(
    y: np.ndarray, x: np.ndarray, weights: np.ndarray, clusters: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int]:
    """Fit WLS and compute CR1 cluster-robust standard errors."""
    n, p = x.shape
    sqrt_w = np.sqrt(weights)[:, None]
    xw = x * sqrt_w
    yw = y * np.sqrt(weights)
    xtwx = xw.T @ xw
    xtwx_inv = np.linalg.inv(xtwx)
    beta = xtwx_inv @ (xw.T @ yw)
    resid = y - x @ beta

    unique_clusters = np.unique(clusters)
    g = len(unique_clusters)
    if g <= p:
        # Fallback to HC1 robust covariance if too few clusters
        u = (weights * resid)[:, None] * x
        meat = u.T @ u
        scale = n / max(n - p, 1)
        vcov = scale * (xtwx_inv @ meat @ xtwx_inv)
        return beta, np.sqrt(np.diag(vcov)), max(n - p, 1)

    meat = np.zeros((p, p), dtype=float)
    for cid in unique_clusters:
        mask = clusters == cid
        score_g = (weights[mask] * resid[mask]) @ x[mask]
        meat += np.outer(score_g, score_g)
    scale = (g / (g - 1.0)) * ((n - 1.0) / max(n - p, 1.0))
    vcov = scale * (xtwx_inv @ meat @ xtwx_inv)
    return beta, np.sqrt(np.diag(vcov)), g - 1


def fat_pet_peese(
    effects: ArrayLike,
    std_errors: ArrayLike,
    cluster_ids: ArrayLike | None = None,
) -> FatPetPeeseResult:
    """Estimate FAT-PET and PEESE publication-bias regressions with inverse-variance weights."""
    y = np.asarray(effects, dtype=float)
    se = np.asarray(std_errors, dtype=float)
    if len(y) < 3 or y.shape != se.shape:
        raise ValueError("FAT-PET-PEESE requires at least 3 paired (effect, std_error) rows")
    if np.any(se <= 0):
        raise ValueError("std_errors must be strictly positive")

    clusters = np.arange(len(y)) if cluster_ids is None else np.asarray(cluster_ids)
    w = 1.0 / (se**2)

    x_pet = np.column_stack([np.ones(len(y)), se])
    b_pet, se_pet, df_pet = _wls_clustered(y, x_pet, w, clusters)
    p_pet0 = float(2.0 * (1.0 - stats.t.cdf(abs(b_pet[0] / se_pet[0]), df=df_pet)))
    p_fat1 = float(2.0 * (1.0 - stats.t.cdf(abs(b_pet[1] / se_pet[1]), df=df_pet)))

    x_peese = np.column_stack([np.ones(len(y)), se**2])
    b_peese, se_peese, df_peese = _wls_clustered(y, x_peese, w, clusters)
    p_peese0 = float(2.0 * (1.0 - stats.t.cdf(abs(b_peese[0] / se_peese[0]), df=df_peese)))

    return FatPetPeeseResult(
        k=len(y),
        n_clusters=len(np.unique(clusters)),
        pet_intercept=float(b_pet[0]),
        pet_se=float(se_pet[0]),
        pet_pvalue=p_pet0,
        fat_slope=float(b_pet[1]),
        fat_se=float(se_pet[1]),
        fat_pvalue=p_fat1,
        peese_intercept=float(b_peese[0]),
        peese_se=float(se_peese[0]),
        peese_pvalue=p_peese0,
    )


@dataclass(frozen=True)
class MetaRegressionCoef:
    """Single regressor row from a random-effects study-clustered meta-regression."""

    term: str
    coef: float
    std_error: float
    t_stat: float
    p_value: float


@dataclass(frozen=True)
class MetaRegressionResult:
    """Random-effects WLS meta-regression with study-clustered CR1 standard errors."""

    k: int
    n_clusters: int
    tau2: float
    r2_weighted: float
    coefficients: list[MetaRegressionCoef]


def meta_regression_clustered(
    df: pd.DataFrame,
    *,
    effect_col: str = "effect_size",
    se_col: str = "std_error",
    moderators: list[str],
    cluster_col: str = "study_id",
) -> MetaRegressionResult:
    """Fit DerSimonian-Laird random-effects meta-regression with CR1 clustered SEs."""
    cols = list(dict.fromkeys([effect_col, se_col, cluster_col, *moderators]))
    sub = df[cols].dropna().copy()
    # Drop zero-variance moderator columns automatically
    kept_mods = [m for m in moderators if float(np.nanstd(sub[m].to_numpy(dtype=float))) > 1e-10]

    y = sub[effect_col].to_numpy(dtype=float)
    se = sub[se_col].to_numpy(dtype=float)
    if len(y) < len(kept_mods) + 3:
        raise ValueError(f"Insufficient rows ({len(y)}) for {len(kept_mods)} moderators")
    if np.any(se <= 0):
        raise ValueError("std_error must be strictly positive")

    re_base = random_effects_dl(y, se)
    tau2 = re_base.tau2
    weights = 1.0 / (se**2 + tau2)

    x_cols = [np.ones(len(y))] + [sub[m].to_numpy(dtype=float) for m in kept_mods]
    x = np.column_stack(x_cols)
    clusters = sub[cluster_col].astype(str).to_numpy()

    beta, se_vec, df_t = _wls_clustered(y, x, weights, clusters)
    yhat = x @ beta
    ybar_w = float(np.sum(weights * y) / np.sum(weights))
    tss_w = float(np.sum(weights * ((y - ybar_w) ** 2)))
    rss_w = float(np.sum(weights * ((y - yhat) ** 2)))
    r2_w = max(0.0, 1.0 - rss_w / tss_w) if tss_w > 0 else 0.0

    names = ["_intercept", *kept_mods]
    coefs: list[MetaRegressionCoef] = []
    for nm, b_i, s_i in zip(names, beta, se_vec, strict=True):
        t_i = float(b_i / s_i) if s_i > 0 else 0.0
        p_i = float(2.0 * (1.0 - stats.t.cdf(abs(t_i), df=df_t)))
        coefs.append(
            MetaRegressionCoef(
                term=nm,
                coef=float(b_i),
                std_error=float(s_i),
                t_stat=t_i,
                p_value=p_i,
            )
        )

    return MetaRegressionResult(
        k=len(y),
        n_clusters=len(np.unique(clusters)),
        tau2=tau2,
        r2_weighted=r2_w,
        coefficients=coefs,
    )
