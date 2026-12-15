"""Multiple-Testing & Autocorrelation-Adjusted Statistical Audit Primitives.

Implements buy-side anti-overfitting statistical diagnostics:
1. **Newey-West Lag-L Bartlett Variance Inflation Factor (VIF)**:
   Adjusts effective sample size ``T_eff = T / VIF`` for serial correlation in daily
   active or hedged returns.
2. **Probabilistic Sharpe Ratio (PSR)** with Lo (2002) / Mertens (2002) higher-moment
   (skewness & Pearson kurtosis) standard error.
3. **Deflated Sharpe Ratio (DSR)** following Bailey & López de Prado (2014), computing
   the expected maximum Sharpe under ``N`` independent null trials via the Euler-Mascheroni
   extreme-value approximation ``SR0(N)`` and solving exact breakeven trial capacity
   ``N*`` at ``DSR = 0.95``.
4. **Benjamini-Hochberg FDR q-values** and **Bonferroni** family-wise p-values.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from .pit_guard import ANNUALIZATION_SESSIONS

EULER_MASCHERONI: float = 0.5772156649015329


def compute_newey_west_vif(
    returns: NDArray[np.float64] | Sequence[float],
    *,
    max_lag: int = 5,
) -> float:
    """Compute Newey-West Bartlett-kernel Variance Inflation Factor ``1 + 2 * sum w_k * rho_k``."""
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 3 or max_lag < 1:
        return 1.0
    xc = r - float(np.mean(r))
    denom = float(np.dot(xc, xc))
    if denom <= 1e-24:
        return 1.0
    lags = min(int(max_lag), n - 2)
    vif = 1.0
    for k in range(1, lags + 1):
        rho_k = float(np.dot(xc[k:], xc[:-k])) / denom
        weight = 1.0 - float(k) / float(lags + 1)
        vif += 2.0 * weight * rho_k
    return float(max(vif, 1e-6))


def _sample_moments(r: NDArray[np.float64]) -> tuple[float, float, float, float]:
    """Return ``(mean, std_ddof1, skewness, pearson_kurtosis)``."""
    n = len(r)
    mean = float(np.mean(r))
    xc = r - mean
    std = float(np.std(r, ddof=1))
    if not math.isfinite(std) or std <= 1e-18 or n < 4:
        return mean, std, 0.0, 3.0
    m2 = float(np.mean(xc * xc))
    m3 = float(np.mean(xc ** 3))
    m4 = float(np.mean(xc ** 4))
    skew = m3 / (m2 ** 1.5) if m2 > 1e-24 else 0.0
    kurt = m4 / (m2 * m2) if m2 > 1e-24 else 3.0
    return mean, std, float(skew), float(kurt)


def expected_max_sr_null(
    n_trials: float,
    *,
    sigma_trials_daily: float | None = None,
    t_eff: float | None = None,
) -> float:
    """Bailey & López de Prado (2014) expected maximum daily SR under ``n_trials`` null trials.

    When ``sigma_trials_daily`` is omitted, uses the canonical null standard error
    ``1 / sqrt(t_eff)`` of daily Sharpe ratios under ``H0: SR = 0``.
    """
    n_f = float(n_trials)
    if n_f <= 1.0:
        return 0.0
    if sigma_trials_daily is None:
        if t_eff is None or t_eff <= 1.0:
            raise ValueError("Either sigma_trials_daily or t_eff > 1 must be provided")
        sigma = 1.0 / math.sqrt(float(t_eff))
    else:
        sigma = float(sigma_trials_daily)
    z1 = float(norm.ppf(1.0 - 1.0 / n_f))
    z2 = float(norm.ppf(1.0 - 1.0 / (n_f * math.e)))
    return float(sigma * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2))


def sr_standard_error_daily(
    sr_daily: float,
    *,
    t_eff: float,
    skewness: float,
    pearson_kurtosis: float,
) -> float:
    """Lo (2002) / Mertens (2002) daily Sharpe standard error adjusting for non-normality."""
    if t_eff <= 1.0:
        return float("nan")
    numer = 1.0 - skewness * sr_daily + ((pearson_kurtosis - 1.0) / 4.0) * (sr_daily ** 2)
    numer = max(numer, 1e-12)
    return math.sqrt(numer / (float(t_eff) - 1.0))


def compute_dsr(
    sr_daily: float,
    *,
    n_trials: float,
    t_eff: float,
    skewness: float = 0.0,
    pearson_kurtosis: float = 3.0,
    sigma_trials_daily: float | None = None,
) -> tuple[float, float]:
    """Return ``(dsr, sr0_daily)`` for observed daily SR against ``n_trials`` null trials."""
    sr0 = expected_max_sr_null(
        n_trials,
        sigma_trials_daily=sigma_trials_daily,
        t_eff=t_eff,
    )
    se = sr_standard_error_daily(
        sr_daily,
        t_eff=t_eff,
        skewness=skewness,
        pearson_kurtosis=pearson_kurtosis,
    )
    if not math.isfinite(se) or se <= 1e-18:
        return float("nan"), sr0
    z = (sr_daily - sr0) / se
    return float(norm.cdf(z)), sr0


def solve_breakeven_trials_n_star(
    sr_daily: float,
    *,
    t_eff: float,
    skewness: float = 0.0,
    pearson_kurtosis: float = 3.0,
    target_dsr: float = 0.95,
    sigma_trials_daily: float | None = None,
) -> float:
    """Solve exact trial count ``N*`` where ``DSR(N*) == target_dsr`` via log-space bisection."""
    se = sr_standard_error_daily(
        sr_daily,
        t_eff=t_eff,
        skewness=skewness,
        pearson_kurtosis=pearson_kurtosis,
    )
    if not math.isfinite(se) or se <= 1e-18:
        return 0.0
    z_target = float(norm.ppf(target_dsr))
    sr0_max = sr_daily - z_target * se
    if sr0_max <= 0.0:
        return 0.0

    # Bisection in log10(N) over [0, 12] (N in [1, 1e12]).
    lo = 0.0
    hi = 12.0
    if (
        expected_max_sr_null(10.0 ** hi, sigma_trials_daily=sigma_trials_daily, t_eff=t_eff)
        <= sr0_max
    ):
        return 10.0 ** hi

    for _ in range(80):
        mid = 0.5 * (lo + hi)
        sr0_mid = expected_max_sr_null(
            10.0 ** mid, sigma_trials_daily=sigma_trials_daily, t_eff=t_eff
        )
        if sr0_mid < sr0_max:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-9:
            break
    return float(10.0 ** (0.5 * (lo + hi)))


def benjamini_hochberg_qvalues(p_values: Sequence[float]) -> NDArray[np.float64]:
    """Compute Benjamini-Hochberg FDR-adjusted ``q``-values preserving input order."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.empty(0, dtype=np.float64)
    if bool(np.any((p < 0.0) | (p > 1.0) | (~np.isfinite(p)))):
        raise ValueError("All p_values must be finite in [0, 1]")
    order = np.argsort(p, kind="mergesort")
    ranked = p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    raw_q = ranked * (float(m) / ranks)
    monotone_q = np.minimum.accumulate(raw_q[::-1])[::-1]
    monotone_q = np.clip(monotone_q, 0.0, 1.0)
    out = np.empty(m, dtype=np.float64)
    out[order] = monotone_q
    return out


def bonferroni_pvalues(
    p_values: Sequence[float],
    *,
    n_tests: int | None = None,
) -> NDArray[np.float64]:
    """Compute Bonferroni-adjusted p-values ``min(1.0, p * M)``."""
    p = np.asarray(p_values, dtype=np.float64)
    m = int(n_tests) if n_tests is not None else len(p)
    if m < 1:
        raise ValueError(f"n_tests must be >= 1, got {m!r}")
    return np.clip(p * float(m), 0.0, 1.0)


@dataclass(frozen=True)
class MultipleTestingAudit:
    """Comprehensive single-stream PSR/DSR statistical audit receipt."""

    sessions: int
    nw_vif: float
    t_eff_nw: float
    sr_daily: float
    sr_ann: float
    skewness: float
    pearson_kurtosis: float
    psr_nw: float
    p_one_sided_nw: float
    dsr_by_n: dict[int, dict[str, float]]
    breakeven_n_star_dsr95_nw: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "sessions": int(self.sessions),
            "nw_vif": round(self.nw_vif, 4),
            "t_eff_nw": round(self.t_eff_nw, 1),
            "sr_daily": round(self.sr_daily, 6),
            "sr_ann": round(self.sr_ann, 4),
            "skewness": round(self.skewness, 4),
            "pearson_kurtosis": round(self.pearson_kurtosis, 4),
            "psr_nw": round(self.psr_nw, 6),
            "p_one_sided_nw": float(self.p_one_sided_nw),
            "dsr_by_n": self.dsr_by_n,
            "breakeven_n_star_dsr95_nw": round(self.breakeven_n_star_dsr95_nw, 1),
        }


def audit_return_stream(
    daily_returns: NDArray[np.float64] | Sequence[float],
    *,
    trial_grid: Sequence[int] = (16, 60, 250, 2013),
    nw_max_lag: int = 5,
    annualization_sessions: float = float(ANNUALIZATION_SESSIONS),
) -> MultipleTestingAudit:
    """Run full Newey-West + higher-moment PSR/DSR/N* statistical audit on a daily return stream."""
    r = np.asarray(daily_returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 10:
        raise ValueError(f"audit_return_stream requires at least 10 finite returns, got {n}")

    mean, std, skew, kurt = _sample_moments(r)
    sr_daily = (mean / std) if (math.isfinite(std) and std > 1e-18) else 0.0
    sr_ann = sr_daily * math.sqrt(float(annualization_sessions))

    vif = compute_newey_west_vif(r, max_lag=nw_max_lag)
    t_eff = max(2.0, float(n) / vif)

    se_nw = sr_standard_error_daily(
        sr_daily, t_eff=t_eff, skewness=skew, pearson_kurtosis=kurt
    )
    z_psr = sr_daily / se_nw
    psr_nw = float(norm.cdf(z_psr))
    p_one_sided_nw = float(norm.sf(z_psr))

    sqrt_ann = math.sqrt(float(annualization_sessions))
    dsr_by_n: dict[int, dict[str, float]] = {}
    for n_trials in trial_grid:
        dsr_val, sr0_daily = compute_dsr(
            sr_daily,
            n_trials=float(n_trials),
            t_eff=t_eff,
            skewness=skew,
            pearson_kurtosis=kurt,
        )
        dsr_by_n[int(n_trials)] = {
            "sr0_ann_null": round(sr0_daily * sqrt_ann, 4),
            "dsr_nw": round(dsr_val, 6),
        }

    n_star = solve_breakeven_trials_n_star(
        sr_daily,
        t_eff=t_eff,
        skewness=skew,
        pearson_kurtosis=kurt,
        target_dsr=0.95,
    )

    return MultipleTestingAudit(
        sessions=n,
        nw_vif=vif,
        t_eff_nw=t_eff,
        sr_daily=sr_daily,
        sr_ann=sr_ann,
        skewness=skew,
        pearson_kurtosis=kurt,
        psr_nw=psr_nw,
        p_one_sided_nw=p_one_sided_nw,
        dsr_by_n=dsr_by_n,
        breakeven_n_star_dsr95_nw=n_star,
    )
