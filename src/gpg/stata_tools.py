"""Stata-free replication toolkit: .dta loader, Blinder-Oaxaca, FFL RIF quantiles, and .do parser."""

from __future__ import annotations

import contextlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyreadstat
from scipy.stats import gaussian_kde

OaxacaReference = Literal["pooled", "omega", "group_a", "group_b", "midpoint"]


@dataclass(frozen=True)
class OaxacaResult:
    """Twofold Blinder-Oaxaca decomposition matching Ben Jann's Stata `oaxaca` conventions.

    Convention: Group A (`group_a_val`, typically male=0) minus Group B (`group_b_val`,
    typically female=1), or pass `group_a_val=1, group_b_val=0` for female minus male.
    `raw_diff = mean_a - mean_b = explained + unexplained`.
    """

    n_total: int
    n_a: int
    n_b: int
    mean_a: float
    mean_b: float
    raw_diff: float
    raw_diff_se: float
    explained: float
    explained_se: float
    unexplained: float
    unexplained_se: float
    reference: OaxacaReference
    covariate_explained: dict[str, float]
    covariate_unexplained: dict[str, float]


@dataclass(frozen=True)
class StataCommandHit:
    """Parsed Stata estimation or sample-construction command from a .do script."""

    file: str
    line: int
    command: str
    statement: str
    pyfixest_hint: str = ""


def read_stata_file(
    path: Path | str, *, apply_value_formats: bool = False
) -> tuple[pd.DataFrame, Any]:
    """Read a Stata .dta (versions 104-119) or SAS .sas7bdat file via pyreadstat."""
    fpath = Path(path)
    suffix = fpath.suffix.lower()
    if suffix == ".dta":
        return pyreadstat.read_dta(str(fpath), apply_value_formats=apply_value_formats)
    if suffix == ".sas7bdat":
        return pyreadstat.read_sas7bdat(str(fpath))
    if suffix == ".sav":
        return pyreadstat.read_sav(str(fpath), apply_value_formats=apply_value_formats)
    raise ValueError(f"Unsupported binary statistical format: {fpath}")


def _wls_fit(y: np.ndarray, x: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted least squares returning (beta, HC1 robust covariance matrix)."""
    n, k = x.shape
    sw = np.sqrt(w)[:, None]
    xw = x * sw
    yw = y * np.sqrt(w)
    xtwx_inv = np.linalg.pinv(xw.T @ xw)
    beta = xtwx_inv @ (xw.T @ yw)
    resid = y - x @ beta
    u = (w * resid)[:, None] * x
    scale = n / max(n - k, 1)
    vcov = scale * (xtwx_inv @ (u.T @ u) @ xtwx_inv)
    return beta, vcov


def oaxaca_blinder(
    df: pd.DataFrame,
    *,
    outcome: str,
    group_col: str,
    covariates: list[str],
    group_a_val: Any = 0,
    group_b_val: Any = 1,
    reference: OaxacaReference = "pooled",
    weight_col: str | None = None,
) -> OaxacaResult:
    """Estimate a twofold Blinder-Oaxaca wage decomposition in pure Python/NumPy.

    Parameters
    ----------
    reference : {"pooled", "omega", "group_a", "group_b", "midpoint"}
        - "pooled": Ben Jann (2008) `oaxaca ..., pooled` (pooled WLS including the group dummy).
        - "omega": Neumark (1988) `oaxaca ..., omega` (pooled WLS omitting the group dummy).
        - "group_a": Oaxaca (1973) using Group A slopes as non-discriminatory structure (`weight(1)`).
        - "group_b": Oaxaca (1973) using Group B slopes as reference (`weight(0)`).
        - "midpoint": Reimers (1983) 0.5 * beta_A + 0.5 * beta_B (`weight(0.5)`).
    """
    cols = [outcome, group_col, *covariates]
    if weight_col:
        cols.append(weight_col)
    sub = df[cols].dropna().copy()

    mask_a = sub[group_col] == group_a_val
    mask_b = sub[group_col] == group_b_val
    sub = sub.loc[mask_a | mask_b].copy()
    is_a = (sub[group_col] == group_a_val).to_numpy()
    is_b = ~is_a

    n_a = int(np.sum(is_a))
    n_b = int(np.sum(is_b))
    if n_a < len(covariates) + 2 or n_b < len(covariates) + 2:
        raise ValueError(f"Insufficient observations in groups ({n_a=}, {n_b=})")

    y = sub[outcome].to_numpy(dtype=float)
    x_cov = sub[covariates].to_numpy(dtype=float)
    x = np.column_stack([np.ones(len(sub)), x_cov])
    w = sub[weight_col].to_numpy(dtype=float) if weight_col else np.ones(len(sub), dtype=float)
    if np.any(w <= 0):
        raise ValueError("Sample weights must be strictly positive")

    ya, xa, wa = y[is_a], x[is_a], w[is_a]
    yb, xb, wb = y[is_b], x[is_b], w[is_b]

    wa_norm = wa / np.sum(wa)
    wb_norm = wb / np.sum(wb)

    mean_ya = float(np.sum(wa_norm * ya))
    mean_yb = float(np.sum(wb_norm * yb))
    raw_diff = mean_ya - mean_yb

    # Group means and covariance of sample covariate means
    xbar_a = wa_norm @ xa
    xbar_b = wb_norm @ xb
    dx_a = xa - xbar_a
    dx_b = xb - xbar_b
    var_xbar_a = (dx_a * (wa_norm**2)[:, None]).T @ dx_a * (n_a / max(n_a - 1, 1))
    var_xbar_b = (dx_b * (wb_norm**2)[:, None]).T @ dx_b * (n_b / max(n_b - 1, 1))

    var_ya = float(np.sum((wa_norm**2) * ((ya - mean_ya) ** 2)) * (n_a / max(n_a - 1, 1)))
    var_yb = float(np.sum((wb_norm**2) * ((yb - mean_yb) ** 2)) * (n_b / max(n_b - 1, 1)))
    raw_diff_se = float(np.sqrt(var_ya + var_yb))

    beta_a, vcov_a = _wls_fit(ya, xa, wa)
    beta_b, vcov_b = _wls_fit(yb, xb, wb)

    if reference == "group_a":
        beta_star = beta_a
        vcov_star = vcov_a
    elif reference == "group_b":
        beta_star = beta_b
        vcov_star = vcov_b
    elif reference == "midpoint":
        beta_star = 0.5 * (beta_a + beta_b)
        vcov_star = 0.25 * (vcov_a + vcov_b)
    elif reference == "pooled":
        # Pooled regression including group indicator (Jann 2008 `pooled` option)
        g_ind = is_b.astype(float)
        x_pool = np.column_stack([x, g_ind])
        b_pool, v_pool = _wls_fit(y, x_pool, w)
        beta_star = b_pool[:-1]
        vcov_star = v_pool[:-1, :-1]
    elif reference == "omega":
        beta_star, vcov_star = _wls_fit(y, x, w)
    else:
        raise ValueError(f"Unknown reference structure: {reference}")

    diff_xbar = xbar_a - xbar_b
    explained = float(diff_xbar @ beta_star)
    unexplained = float(xbar_a @ (beta_a - beta_star) + xbar_b @ (beta_star - beta_b))

    # Jann (2008) delta-method variance accounting for stochastic regressors X
    var_explained = float(
        diff_xbar @ vcov_star @ diff_xbar + beta_star @ (var_xbar_a + var_xbar_b) @ beta_star
    )
    if reference == "group_a":
        db_b = beta_a - beta_b
        var_unexp = float(xbar_b @ (vcov_a + vcov_b) @ xbar_b + db_b @ var_xbar_b @ db_b)
    elif reference == "group_b":
        db_a = beta_a - beta_b
        var_unexp = float(xbar_a @ (vcov_a + vcov_b) @ xbar_a + db_a @ var_xbar_a @ db_a)
    else:
        da = beta_a - beta_star
        db = beta_star - beta_b
        var_unexp = float(
            xbar_a @ vcov_a @ xbar_a
            + xbar_b @ vcov_b @ xbar_b
            + da @ var_xbar_a @ da
            + db @ var_xbar_b @ db
        )

    cov_exp: dict[str, float] = {}
    cov_unexp: dict[str, float] = {"_cons": float(beta_a[0] - beta_b[0])}
    for idx, cname in enumerate(covariates, start=1):
        cov_exp[cname] = float((xbar_a[idx] - xbar_b[idx]) * beta_star[idx])
        cov_unexp[cname] = float(
            xbar_a[idx] * (beta_a[idx] - beta_star[idx])
            + xbar_b[idx] * (beta_star[idx] - beta_b[idx])
        )

    return OaxacaResult(
        n_total=n_a + n_b,
        n_a=n_a,
        n_b=n_b,
        mean_a=mean_ya,
        mean_b=mean_yb,
        raw_diff=raw_diff,
        raw_diff_se=raw_diff_se,
        explained=explained,
        explained_se=float(np.sqrt(max(var_explained, 0.0))),
        unexplained=unexplained,
        unexplained_se=float(np.sqrt(max(var_unexp, 0.0))),
        reference=reference,
        covariate_explained=cov_exp,
        covariate_unexplained=cov_unexp,
    )


def rif_quantile(
    values: pd.Series | np.ndarray,
    quantile: float,
    weights: pd.Series | np.ndarray | None = None,
    bw_method: str | float | None = None,
) -> np.ndarray:
    """Compute Firpo, Fortin & Lemieux (2009) Recentered Influence Function for quantile tau.

    Regressing `rif_quantile(y, tau)` on covariates X (and high-dimensional fixed effects
    via `pyfixest.feols`) replicates Stata's `rifreg` and `rifhdreg`.
    """
    if not (0.0 < quantile < 1.0):
        raise ValueError("quantile must be strictly between 0 and 1")
    y = np.asarray(values, dtype=float)
    if weights is None:
        q_tau = float(np.quantile(y, quantile))
        kde = gaussian_kde(y, bw_method=bw_method)
    else:
        w = np.asarray(weights, dtype=float)
        sorter = np.argsort(y)
        y_sorted = y[sorter]
        w_sorted = w[sorter]
        cdf = np.cumsum(w_sorted) / np.sum(w_sorted)
        q_tau = float(np.interp(quantile, cdf, y_sorted))
        kde = gaussian_kde(y, weights=w / np.sum(w), bw_method=bw_method)

    f_q = float(kde.evaluate([q_tau])[0])
    if f_q <= 1e-12:
        raise ValueError(f"Estimated density at quantile {quantile} ({q_tau:.4f}) is near zero")
    indicator = (y <= q_tau).astype(float)
    return q_tau + (quantile - indicator) / f_q


ESTIMATION_CMDS = {
    "reg",
    "regress",
    "areg",
    "reghdfe",
    "ivreghdfe",
    "xtreg",
    "ivregress",
    "ivreg2",
    "oaxaca",
    "oaxaca_rif",
    "rifreg",
    "rifhdreg",
    "qreg",
    "sqreg",
    "qreg2",
    "heckman",
    "probit",
    "logit",
    "ppmlhdfe",
    "csdid",
    "did_multiplegt",
    "eventstudyinteract",
}

SAMPLE_CMDS = {"keep", "drop", "global", "local"}


def _suggest_python_equivalent(cmd: str, stmt: str) -> str:
    low_cmd = cmd.lower()
    absorb_m = re.search(r"\babsorb\(([^)]+)\)", stmt, re.IGNORECASE)
    cluster_m = re.search(
        r"\b(?:vce\(\s*cluster\s+([^)]+)\)|cluster\(([^)]+)\))", stmt, re.IGNORECASE
    )
    cl_var = (cluster_m.group(1) or cluster_m.group(2)).strip() if cluster_m else None
    vcov_str = f"{{'CRV1': '{cl_var}'}}" if cl_var else "'hetero'"

    if low_cmd in ("reg", "regress", "areg", "reghdfe", "xtreg"):
        fe_part = f" | {absorb_m.group(1).strip().replace(' ', ' + ')}" if absorb_m else ""
        return f"pyfixest.feols('y ~ x{fe_part}', data=df, vcov={vcov_str})"
    if low_cmd in ("ivreghdfe", "ivregress", "ivreg2"):
        return f"pyfixest.feols('y ~ controls | fe | endog ~ instr', data=df, vcov={vcov_str})"
    if low_cmd == "oaxaca":
        return "gpg.stata_tools.oaxaca_blinder(df, outcome=..., group_col=..., covariates=..., reference='pooled')"
    if low_cmd in ("rifreg", "rifhdreg", "oaxaca_rif"):
        return "df['rif_q'] = gpg.stata_tools.rif_quantile(df['y'], 0.5); pyfixest.feols('rif_q ~ x', data=df)"
    if low_cmd in ("qreg", "sqreg", "qreg2"):
        return "statsmodels.regression.quantile_regression.QuantReg(y, X).fit(q=0.5)"
    if low_cmd == "heckman":
        return "statsmodels / two-step inverse-Mills-ratio Heckman selection model"
    return ""


def parse_do_file(path: Path, rel_name: str | None = None) -> list[StataCommandHit]:
    """Parse a Stata .do file into logical statements and extract regression/macro blueprints."""
    raw = path.read_text(encoding="utf-8", errors="ignore")
    # Remove /* ... */ block comments while preserving newlines
    raw = re.sub(
        r"/\*.*?\*/",
        lambda m: "\n" * m.group(0).count("\n"),
        raw,
        flags=re.DOTALL,
    )
    lines = raw.splitlines()
    hits: list[StataCommandHit] = []
    label = rel_name or path.name

    buf = ""
    start_line = 1
    for lineno, line in enumerate(lines, start=1):
        # Strip trailing // comments (not inside URLs http://)
        cleaned = re.sub(r"(?<!:)//.*$", "", line).rstrip()
        stripped = cleaned.strip()
        if not buf:
            start_line = lineno
        if stripped.startswith("*") and not buf:
            continue
        if cleaned.endswith("///"):
            buf += " " + cleaned[:-3].strip()
            continue
        stmt = (buf + " " + stripped).strip()
        buf = ""
        if not stmt:
            continue

        # Strip common Stata prefixes like quietly:, capture:, xi:, bysort ...:, eststo ...:
        core = re.sub(
            r"^(?:(?:quietly|qui|capture|cap|noisily|noi|xi|version\s+[\d.]+)\s*:?\s*)+",
            "",
            stmt,
            flags=re.IGNORECASE,
        )
        core = re.sub(r"^eststo(?:\s+[A-Za-z0-9_]+)?\s*:\s*", "", core, flags=re.IGNORECASE)
        core = re.sub(r"^bysort\s+[^:]+:\s*", "", core, flags=re.IGNORECASE)

        tokens = core.split()
        if not tokens:
            continue
        first = tokens[0].lower().rstrip(",")
        if first in ESTIMATION_CMDS or (
            first in SAMPLE_CMDS
            and (len(tokens) > 1 and (first in ("global", "local") or tokens[1].lower() == "if"))
        ):
            hits.append(
                StataCommandHit(
                    file=label,
                    line=start_line,
                    command=first,
                    statement=stmt[:500],
                    pyfixest_hint=_suggest_python_equivalent(first, stmt)
                    if first in ESTIMATION_CMDS
                    else "",
                )
            )
    return hits


def audit_study_stata_scripts(study_dir: Path) -> dict[str, Any]:
    """Scan all .do files for a study (materializing on-demand from R2 to F:\\ if evicted)."""
    from gpg.storage import materialize_study

    sid = study_dir.name
    extracted = study_dir / "upstream" / "extracted"
    if not (extracted.exists() and any(extracted.rglob("*.do"))):
        with contextlib.suppress(Exception):
            extracted = materialize_study(sid, unpack=True)
    do_files = sorted(extracted.rglob("*.do")) if extracted.exists() else []
    all_hits: list[StataCommandHit] = []
    for fpath in do_files:
        rel = fpath.relative_to(extracted).as_posix()
        # Skip vendored third-party ado test suites
        if any(part in ("ado", "plus", "userprogs") for part in Path(rel).parts):
            continue
        all_hits.extend(parse_do_file(fpath, rel_name=rel))

    est_hits = [h for h in all_hits if h.command in ESTIMATION_CMDS]
    sample_hits = [h for h in all_hits if h.command not in ESTIMATION_CMDS]
    return {
        "study_id": study_dir.name,
        "do_files_scanned": len(do_files),
        "estimation_commands_found": len(est_hits),
        "macro_and_sample_rules_found": len(sample_hits),
        "estimations": [h.__dict__ for h in est_hits[:100]],
        "macros_and_filters": [h.__dict__ for h in sample_hits[:100]],
    }
