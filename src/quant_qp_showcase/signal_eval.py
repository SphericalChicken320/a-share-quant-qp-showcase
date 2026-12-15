"""Layer 2 Generic Signal Evaluation, Decay, Monotonicity & Purged Walk-Forward Primitives.

Provides vendor-neutral, formula-free research infrastructure for screening and
routing alpha signals before portfolio construction:
1. **Cross-Sectional RankIC & Newey-West t-stat**: Evaluates predictive rank
   correlation over arbitrary holding horizons with Bartlett-kernel autocorrelation
   adjustment for overlapping multi-day labels.
2. **Multi-Horizon IC Decay & Autocorrelation Half-Life**: Measures signal alpha
   persistence and turnover profile to match signals to appropriate rebalance
   cadences (fast vs. slow sleeves).
3. **Quantile Monotonicity Diagnostics**: Quantifies cross-sectional monotonicity
   and Top-Bottom spread to distinguish clean linear factors from non-monotonic /
   tail-hook features better suited for tree models or hard exclusions.
4. **Purged + Embargo Walk-Forward Split Generator**: Strictly causal rolling or
   expanding train/validation splits enforcing a mandatory purge gap of at least
   the forward label horizon so training targets never peek into validation dates.
5. **Dual-Track Analytical IR Blending**: Closed-form active Information Ratio
   diversification formula for combining two low-correlation alpha tracks.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .stats_audit import compute_newey_west_vif


@dataclass(frozen=True)
class RankIcAudit:
    """Summary of cross-sectional Spearman RankIC diagnostics."""

    horizon: int
    n_days: int
    mean_ic: float
    std_ic: float
    icir: float
    nw_vif: float
    nw_t_stat: float
    positive_ratio: float
    daily_ic: pd.Series


@dataclass(frozen=True)
class QuantileProfile:
    """Cross-sectional quantile bucket forward-return monotonicity profile."""

    n_quantiles: int
    quantile_means: dict[int, float]
    top_bottom_spread: float
    spearman_monotonicity: float


@dataclass(frozen=True)
class WalkForwardSplit:
    """Strictly causal purged walk-forward train/validation date split."""

    fold_id: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    purge_gap_sessions: int
    embargo_sessions: int


def compute_forward_returns(
    post_adj_close: pd.DataFrame,
    *,
    horizon: int = 5,
) -> pd.DataFrame:
    """Compute strictly forward simple returns ``close[t + h] / close[t] - 1`` aligned to date ``t``.

    The trailing ``horizon`` rows are ``NaN`` so no forward return ever reads past
    the observed sample boundary.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    close = post_adj_close.astype(np.float64)
    return close.shift(-int(horizon)) / close - 1.0


def _cross_sectional_rank_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Fast Spearman rank correlation on two 1D finite arrays."""
    rx = pd.Series(x).rank(method="average").to_numpy(dtype=np.float64)
    ry = pd.Series(y).rank(method="average").to_numpy(dtype=np.float64)
    rx = rx - float(np.mean(rx))
    ry = ry - float(np.mean(ry))
    denom = float(np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    if denom <= 1e-18:
        return float("nan")
    return float(np.dot(rx, ry) / denom)


def compute_daily_rank_ic(
    signal_panel: pd.DataFrame,
    forward_returns: pd.DataFrame,
    *,
    horizon: int = 5,
    min_valid: int = 20,
    nw_lag: int | None = None,
) -> RankIcAudit:
    """Compute daily cross-sectional Spearman RankIC and Newey-West adjusted t-stat."""
    common_dates = signal_panel.index.intersection(forward_returns.index)
    common_cols = signal_panel.columns.intersection(forward_returns.columns)
    sig = signal_panel.loc[common_dates, common_cols].to_numpy(dtype=np.float64)
    fwd = forward_returns.loc[common_dates, common_cols].to_numpy(dtype=np.float64)

    ic_vals: list[float] = []
    ic_dates: list[pd.Timestamp] = []
    for i, dt in enumerate(common_dates):
        s_row = sig[i]
        r_row = fwd[i]
        ok = np.isfinite(s_row) & np.isfinite(r_row)
        if int(ok.sum()) < int(min_valid):
            continue
        rho = _cross_sectional_rank_corr(s_row[ok], r_row[ok])
        if math.isfinite(rho):
            ic_vals.append(rho)
            ic_dates.append(pd.Timestamp(dt))

    daily_ic = pd.Series(ic_vals, index=pd.DatetimeIndex(ic_dates), name=f"rank_ic_{horizon}d")
    n_days = len(daily_ic)
    if n_days < 3:
        return RankIcAudit(
            horizon=int(horizon),
            n_days=n_days,
            mean_ic=float("nan"),
            std_ic=float("nan"),
            icir=float("nan"),
            nw_vif=1.0,
            nw_t_stat=float("nan"),
            positive_ratio=float("nan"),
            daily_ic=daily_ic,
        )

    arr = daily_ic.to_numpy(dtype=np.float64)
    mean_ic = float(np.mean(arr))
    std_ic = float(np.std(arr, ddof=1))
    icir = mean_ic / std_ic if std_ic > 1e-18 else float("nan")
    lag = int(nw_lag) if nw_lag is not None else max(int(horizon) - 1, 5)
    vif = compute_newey_west_vif(arr, max_lag=lag)
    se_nw = std_ic * math.sqrt(vif / float(n_days))
    nw_t = mean_ic / se_nw if se_nw > 1e-18 else float("nan")
    pos_ratio = float(np.mean(arr > 0.0))

    return RankIcAudit(
        horizon=int(horizon),
        n_days=n_days,
        mean_ic=mean_ic,
        std_ic=std_ic,
        icir=icir,
        nw_vif=vif,
        nw_t_stat=nw_t,
        positive_ratio=pos_ratio,
        daily_ic=daily_ic,
    )


def compute_ic_decay_and_autocorr(
    signal_panel: pd.DataFrame,
    post_adj_close: pd.DataFrame,
    *,
    horizons: Sequence[int] = (1, 5, 10, 20),
    autocorr_lags: Sequence[int] = (1, 5, 10, 20),
    min_valid: int = 20,
) -> dict[str, Any]:
    """Compute multi-horizon RankIC decay and cross-sectional rank autocorrelation half-life."""
    ic_by_horizon: dict[int, dict[str, float]] = {}
    for h in horizons:
        fwd = compute_forward_returns(post_adj_close, horizon=int(h))
        audit = compute_daily_rank_ic(signal_panel, fwd, horizon=int(h), min_valid=min_valid)
        ic_by_horizon[int(h)] = {
            "mean_ic": audit.mean_ic,
            "icir": audit.icir,
            "nw_t_stat": audit.nw_t_stat,
            "n_days": float(audit.n_days),
        }

    # Cross-sectional rank autocorrelation across lags.
    ranked = signal_panel.rank(axis=1, pct=True)
    arr = ranked.to_numpy(dtype=np.float64)
    n_t = arr.shape[0]
    autocorr_by_lag: dict[int, float] = {}
    for lag in autocorr_lags:
        lag_i = int(lag)
        if lag_i < 1 or lag_i >= n_t:
            autocorr_by_lag[lag_i] = float("nan")
            continue
        corrs: list[float] = []
        for t in range(lag_i, n_t):
            x = arr[t]
            y = arr[t - lag_i]
            ok = np.isfinite(x) & np.isfinite(y)
            if int(ok.sum()) < int(min_valid):
                continue
            xc = x[ok] - float(np.mean(x[ok]))
            yc = y[ok] - float(np.mean(y[ok]))
            denom = float(np.sqrt(np.dot(xc, xc) * np.dot(yc, yc)))
            if denom > 1e-18:
                corrs.append(float(np.dot(xc, yc) / denom))
        autocorr_by_lag[lag_i] = float(np.mean(corrs)) if corrs else float("nan")

    # Estimate autocorrelation half-life (sessions until rank autocorr drops to 0.5).
    half_life = float("nan")
    sorted_lags = sorted(k for k, v in autocorr_by_lag.items() if math.isfinite(v))
    if sorted_lags:
        prev_lag = 0
        prev_ac = 1.0
        for lag_i in sorted_lags:
            ac = autocorr_by_lag[lag_i]
            if ac <= 0.5:
                if prev_ac > 0.5 and ac > 0.0:
                    # Log-linear interpolation for exponential decay.
                    half_life = prev_lag + (lag_i - prev_lag) * (
                        math.log(0.5 / prev_ac) / math.log(ac / prev_ac)
                    )
                else:
                    frac = (prev_ac - 0.5) / max(prev_ac - ac, 1e-12)
                    half_life = prev_lag + (lag_i - prev_lag) * frac
                break
            prev_lag = lag_i
            prev_ac = ac
        if not math.isfinite(half_life) and sorted_lags:
            last_lag = sorted_lags[-1]
            last_ac = autocorr_by_lag[last_lag]
            if 0.0 < last_ac < 1.0:
                half_life = float(last_lag * math.log(0.5) / math.log(last_ac))

    return {
        "ic_decay": ic_by_horizon,
        "rank_autocorr": autocorr_by_lag,
        "autocorr_half_life_sessions": float(half_life),
    }


def compute_quantile_monotonicity(
    signal_panel: pd.DataFrame,
    forward_returns: pd.DataFrame,
    *,
    n_quantiles: int = 5,
    min_valid: int = 25,
) -> QuantileProfile:
    """Evaluate cross-sectional quantile bucket forward returns and monotonicity."""
    if n_quantiles < 3:
        raise ValueError(f"n_quantiles must be >= 3, got {n_quantiles}")
    common_dates = signal_panel.index.intersection(forward_returns.index)
    common_cols = signal_panel.columns.intersection(forward_returns.columns)
    sig = signal_panel.loc[common_dates, common_cols].to_numpy(dtype=np.float64)
    fwd = forward_returns.loc[common_dates, common_cols].to_numpy(dtype=np.float64)

    bucket_returns: dict[int, list[float]] = {q: [] for q in range(1, n_quantiles + 1)}
    for i in range(len(common_dates)):
        s_row = sig[i]
        r_row = fwd[i]
        ok = np.isfinite(s_row) & np.isfinite(r_row)
        n_ok = int(ok.sum())
        if n_ok < max(int(min_valid), int(n_quantiles) * 2):
            continue
        order = np.argsort(s_row[ok], kind="mergesort")
        r_sorted = r_row[ok][order]
        splits = np.array_split(r_sorted, n_quantiles)
        for q_idx, grp in enumerate(splits, start=1):
            if len(grp) > 0:
                bucket_returns[q_idx].append(float(np.mean(grp)))

    q_means = {
        q: (float(np.mean(vals)) if vals else float("nan"))
        for q, vals in bucket_returns.items()
    }
    means_arr = np.array([q_means[q] for q in range(1, n_quantiles + 1)], dtype=np.float64)
    if np.all(np.isfinite(means_arr)):
        mono_res = spearmanr(np.arange(1, n_quantiles + 1, dtype=np.float64), means_arr)
        monotonicity = float(mono_res.statistic)
        spread = float(q_means[n_quantiles] - q_means[1])
    else:
        monotonicity = float("nan")
        spread = float("nan")

    return QuantileProfile(
        n_quantiles=int(n_quantiles),
        quantile_means=q_means,
        top_bottom_spread=spread,
        spearman_monotonicity=monotonicity,
    )


def generate_purged_walk_forward_splits(
    dates: pd.DatetimeIndex | Sequence[pd.Timestamp],
    *,
    train_sessions: int,
    val_sessions: int,
    step_sessions: int | None = None,
    purge_gap_sessions: int = 5,
    embargo_sessions: int = 0,
    expanding: bool = False,
) -> list[WalkForwardSplit]:
    """Generate strictly causal Purged + Embargo walk-forward train/validation splits.

    Enforces ``train_end_idx + purge_gap_sessions < val_start_idx`` so that a
    forward label of length ``purge_gap_sessions`` computed on ``train_end``
    never touches any price observation in ``[val_start, val_end]``.
    """
    idx = pd.DatetimeIndex(dates).sort_values().unique()
    n = len(idx)
    if train_sessions < 10 or val_sessions < 1:
        raise ValueError("train_sessions must be >= 10 and val_sessions >= 1")
    if purge_gap_sessions < 0 or embargo_sessions < 0:
        raise ValueError("purge_gap_sessions and embargo_sessions must be >= 0")

    step = int(step_sessions) if step_sessions is not None else int(val_sessions)
    if step < 1:
        raise ValueError(f"step_sessions must be >= 1, got {step}")

    splits: list[WalkForwardSplit] = []
    fold_id = 0
    val_start_i = int(train_sessions) + int(purge_gap_sessions)

    while val_start_i + int(val_sessions) <= n:
        train_end_i = val_start_i - int(purge_gap_sessions) - 1
        train_start_i = 0 if expanding else (train_end_i - int(train_sessions) + 1)
        val_end_i = val_start_i + int(val_sessions) - 1
        if train_start_i < 0 or train_end_i <= train_start_i:
            break

        # Hard invariant: strictly causal gap of at least purge_gap_sessions.
        assert train_end_i + int(purge_gap_sessions) < val_start_i

        splits.append(
            WalkForwardSplit(
                fold_id=fold_id,
                train_start=pd.Timestamp(idx[train_start_i]),
                train_end=pd.Timestamp(idx[train_end_i]),
                val_start=pd.Timestamp(idx[val_start_i]),
                val_end=pd.Timestamp(idx[val_end_i]),
                purge_gap_sessions=int(purge_gap_sessions),
                embargo_sessions=int(embargo_sessions),
            )
        )
        fold_id += 1
        val_start_i += step + int(embargo_sessions)

    return splits


def theoretical_blend_ir(
    ir_a: float,
    ir_b: float,
    corr: float,
    *,
    weight_a: float = 0.5,
    vol_a: float = 1.0,
    vol_b: float = 1.0,
) -> float:
    """Analytical blended Information Ratio for combining two active return tracks.

    For equal tracking errors (``vol_a == vol_b == 1.0``) and 50/50 weights:
        ``IR_blend = 0.5 * (IR_a + IR_b) / sqrt(0.5 * (1 + corr))``
    """
    if not (-1.0 < float(corr) <= 1.0):
        raise ValueError(f"corr must lie in (-1, 1], got {corr}")
    if not (0.0 <= float(weight_a) <= 1.0):
        raise ValueError(f"weight_a must lie in [0, 1], got {weight_a}")
    if vol_a <= 0.0 or vol_b <= 0.0:
        raise ValueError("vol_a and vol_b must be positive")

    wb = 1.0 - float(weight_a)
    wa = float(weight_a)
    num = wa * float(ir_a) * float(vol_a) + wb * float(ir_b) * float(vol_b)
    var = (wa * vol_a) ** 2 + (wb * vol_b) ** 2 + 2.0 * wa * wb * vol_a * vol_b * float(corr)
    return float(num / math.sqrt(max(var, 1e-18)))
