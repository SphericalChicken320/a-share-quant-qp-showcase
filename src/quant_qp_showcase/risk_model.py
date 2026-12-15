"""Strictly causal 8-dim Lite-Barra style risk model & exact O(T^2 N) Ledoit-Wolf shrinkage.

Two core components:
1. **8-Dimensional Lite-Barra Style Exposures** (``build_lite_barra_style_panels``):
   - ``Size_Large``: ``ln(circ_mv)``
   - ``Liq_High``: ``ln(1 + MA20(amount))``
   - ``Value_BP``: ``1 / PB``
   - ``DivYield``: dividend yield (0.0 for non-payers inside candidate pool)
   - ``Mom120``: ``close(t-20) / close(t-120) - 1`` (skip-month momentum)
   - ``Rev20``: ``close(t) / close(t-20) - 1`` (short-term reversal)
   - ``Vol60``: 60-session rolling daily return std (``ddof=1``)
   - ``Beta120``: 120-session rolling OLS beta vs market return
   Every style is cross-sectionally MAD-3sigma winsorized and Z-scored strictly
   inside the active candidate pool on every session. Non-PIT industry labels
   without announcement timestamps are intentionally excluded.

2. **Exact Low-Rank + Diagonal Ledoit-Wolf (2004) Shrinkage Covariance**
   (``compute_ledoit_wolf_low_rank``, ``evaluate_lw_active_var_ann``):
   Computes optimal shrinkage intensity ``delta`` and target variance ``mu = tr(S)/N``
   via the ``T x T`` Gram matrix ``G = R R^T`` in :math:`O(T^2 N)` time without
   materializing any ``N x N`` covariance matrix, matching the dense Ledoit-Wolf
   matrix to ``< 1e-10`` while enabling fast convex QP solves for ``N = 1,000+``.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import NDArray
import pandas as pd

from .pit_guard import ANNUALIZATION_SESSIONS

LITE_BARRA_STYLES: tuple[str, ...] = (
    "Size_Large",
    "Liq_High",
    "Value_BP",
    "DivYield",
    "Mom120",
    "Rev20",
    "Vol60",
    "Beta120",
)

DEFAULT_COV_WINDOW: int = 120
DEFAULT_COV_MIN_PERIODS: int = 20


def _ensure_datetime_index(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.DatetimeIndex(pd.to_datetime(out.index), name="trade_date")
    elif out.index.name != "trade_date":
        out.index = out.index.rename("trade_date")
    if not out.index.is_monotonic_increasing:
        out = out.sort_index()
    return out


def cross_sectional_mad_zscore(
    raw: pd.DataFrame,
    pool_mask: pd.DataFrame,
    *,
    mad_sigma: float = 3.0,
) -> pd.DataFrame:
    """Winsorize with MAD-k*sigma and Z-score (``ddof=1``) strictly inside ``pool_mask`` per date."""
    if not math.isfinite(mad_sigma) or mad_sigma <= 0.0:
        raise ValueError(f"mad_sigma must be positive finite, got {mad_sigma!r}")

    aligned_raw = raw.reindex(index=pool_mask.index, columns=pool_mask.columns).astype(np.float64)
    mask_arr = pool_mask.to_numpy(dtype=bool, copy=False)
    arr = aligned_raw.to_numpy(dtype=np.float64, copy=False)
    valid = mask_arr & np.isfinite(arr)

    out = np.full(arr.shape, np.nan, dtype=np.float64)
    scale_factor = 1.4826 * float(mad_sigma)

    for i in range(arr.shape[0]):
        row_valid = valid[i]
        if int(row_valid.sum()) < 2:
            continue
        vals = arr[i, row_valid]
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        if math.isfinite(mad) and mad > 0.0:
            bound = scale_factor * mad
            vals = np.clip(vals, med - bound, med + bound)
        if float(np.ptp(vals)) == 0.0:
            continue
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1))
        if not math.isfinite(std) or std <= 0.0:
            continue
        out[i, row_valid] = (vals - mean) / std

    return pd.DataFrame(out, index=pool_mask.index, columns=pool_mask.columns, dtype=np.float64)


def _compute_rolling_beta(
    daily_ret: pd.DataFrame,
    market_ret: pd.Series,
    *,
    window: int = 120,
) -> pd.DataFrame:
    """Compute strictly causal complete-window rolling OLS beta of each stock vs market return."""
    mkt = market_ret.reindex(daily_ret.index).astype(np.float64)
    mkt_arr = mkt.to_numpy(dtype=np.float64, copy=False)
    ret_arr = daily_ret.to_numpy(dtype=np.float64, copy=False)
    n_rows, n_cols = ret_arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < window or n_cols == 0:
        return pd.DataFrame(out, index=daily_ret.index, columns=daily_ret.columns, dtype=np.float64)

    mkt_windows = np.lib.stride_tricks.sliding_window_view(mkt_arr, window_shape=window)
    ret_windows = np.lib.stride_tricks.sliding_window_view(ret_arr, window_shape=window, axis=0)
    mkt_finite = np.isfinite(mkt_windows).all(axis=1)
    ret_finite = np.isfinite(ret_windows).all(axis=2)

    for idx in range(mkt_windows.shape[0]):
        if not mkt_finite[idx]:
            continue
        x = mkt_windows[idx]
        xm = x - float(np.mean(x))
        var_x = float(np.dot(xm, xm))
        if not math.isfinite(var_x) or var_x <= 1e-18:
            continue
        valid_cols = ret_finite[idx]
        if not valid_cols.any():
            continue
        y = ret_windows[idx, valid_cols, :]
        ym = y - np.mean(y, axis=1, keepdims=True)
        out[idx + window - 1, valid_cols] = (ym @ xm) / var_x

    return pd.DataFrame(out, index=daily_ret.index, columns=daily_ret.columns, dtype=np.float64)


def build_lite_barra_style_panels(
    close: pd.DataFrame,
    amount: pd.DataFrame,
    circ_mv: pd.DataFrame,
    pb: pd.DataFrame,
    dv_ratio: pd.DataFrame,
    pool_mask: pd.DataFrame,
    *,
    market_return: pd.Series | None = None,
    mad_sigma: float = 3.0,
) -> dict[str, pd.DataFrame]:
    """Build 8 strictly causal, cross-sectionally standardized Lite-Barra style panels."""
    pool_df = _ensure_datetime_index(pool_mask).fillna(False).astype(bool)
    close_df = _ensure_datetime_index(close)
    amount_df = _ensure_datetime_index(amount)
    circ_mv_df = _ensure_datetime_index(circ_mv)
    pb_df = _ensure_datetime_index(pb)
    dv_df = _ensure_datetime_index(dv_ratio)

    ts_dates = pd.DatetimeIndex(close_df.index.union(pool_df.index)).sort_values()
    ts_dates.name = "trade_date"
    cols = pool_df.columns

    close_al = close_df.reindex(index=ts_dates, columns=cols).astype(np.float64)
    amount_al = amount_df.reindex(index=ts_dates, columns=cols).astype(np.float64)
    circ_mv_al = circ_mv_df.reindex(index=ts_dates, columns=cols).astype(np.float64)
    pb_al = pb_df.reindex(index=ts_dates, columns=cols).astype(np.float64)
    dv_al = dv_df.reindex(index=ts_dates, columns=cols).astype(np.float64)
    pool_full = pool_df.reindex(index=ts_dates, columns=cols).fillna(False).astype(bool)

    close_pos = close_al.where(np.isfinite(close_al) & (close_al > 0.0))
    prev_close = close_pos.shift(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        daily_ret = (close_pos / prev_close - 1.0).where(close_pos.notna() & prev_close.notna())
        circ_pos = circ_mv_al.where(np.isfinite(circ_mv_al) & (circ_mv_al > 0.0))
        raw_size = pd.DataFrame(
            np.log(circ_pos.to_numpy(dtype=np.float64)),
            index=ts_dates,
            columns=cols,
            dtype=np.float64,
        )
        amt_nonneg = amount_al.where(np.isfinite(amount_al) & (amount_al >= 0.0))
        amt_ma20 = amt_nonneg.rolling(20, min_periods=20).mean()
        raw_liq = pd.DataFrame(
            np.log1p(amt_ma20.to_numpy(dtype=np.float64)),
            index=ts_dates,
            columns=cols,
            dtype=np.float64,
        )
        raw_value = (1.0 / pb_al).where(np.isfinite(pb_al) & (pb_al > 0.0))

    dv_nonneg = dv_al.where(np.isfinite(dv_al) & (dv_al >= 0.0))
    raw_div = dv_nonneg.fillna(0.0).where(pool_full)

    c20 = close_pos.shift(20)
    c120 = close_pos.shift(120)
    with np.errstate(divide="ignore", invalid="ignore"):
        raw_mom120 = (c20 / c120 - 1.0).where(c20.notna() & c120.notna())
        raw_rev20 = (close_pos / c20 - 1.0).where(close_pos.notna() & c20.notna())

    raw_vol60 = daily_ret.rolling(60, min_periods=60).std(ddof=1)

    if market_return is not None:
        mkt_series = market_return.copy()
        if not isinstance(mkt_series.index, pd.DatetimeIndex):
            mkt_series.index = pd.DatetimeIndex(pd.to_datetime(mkt_series.index), name="trade_date")
        mkt_ret = mkt_series.reindex(ts_dates).astype(np.float64)
    else:
        pool_has_members = pool_full.any(axis=1)
        pool_eq_ret = daily_ret.where(pool_full).mean(axis=1)
        all_eq_ret = daily_ret.mean(axis=1)
        mkt_ret = pool_eq_ret.where(pool_has_members, all_eq_ret)

    raw_beta120 = _compute_rolling_beta(daily_ret, mkt_ret, window=120)

    raw_map: dict[str, pd.DataFrame] = {
        "Size_Large": raw_size,
        "Liq_High": raw_liq,
        "Value_BP": raw_value,
        "DivYield": raw_div,
        "Mom120": raw_mom120,
        "Rev20": raw_rev20,
        "Vol60": raw_vol60,
        "Beta120": raw_beta120,
    }

    return {
        style_name: cross_sectional_mad_zscore(
            raw_map[style_name],
            pool_df,
            mad_sigma=mad_sigma,
        )
        for style_name in LITE_BARRA_STYLES
    }


@dataclass(frozen=True)
class LedoitWolfLowRank:
    """Exact low-rank + diagonal representation of Ledoit-Wolf shrunk covariance ``Sigma_t``."""

    R_centered: NDArray[np.float64]  # shape (T, N), demeaned per valid stock, 0.0 elsewhere
    delta: float                     # optimal shrinkage intensity in [0, 1]
    mu: float                        # target scalar variance tr(S) / N
    T: int                           # return sessions in trailing window
    n_valid_stocks: int              # stocks meeting min_periods


def compute_ledoit_wolf_low_rank(
    ret_window: NDArray[np.float64],
    *,
    min_periods: int = DEFAULT_COV_MIN_PERIODS,
) -> LedoitWolfLowRank:
    """Compute exact Ledoit-Wolf (2004) shrinkage parameters in :math:`O(T^2 N)` via Gram matrix.

    Given strictly trailing daily return matrix ``ret_window`` of shape ``(T, N)``:
    - Each stock column with ``>= min_periods`` finite observations is demeaned over its finite
      rows and missing entries are filled with ``0.0``.
    - Sample covariance ``S = (1 / T) * R^T R``; shrinkage target ``F = mu * I`` with
      ``mu = tr(S) / N``.
    - Using the exact ``T x T`` Gram matrix ``G = R R^T``:
        ``tr(S) = tr(G) / T``,
        ``||S||_F^2 = ||G||_F^2 / T^2``,
        ``||S - mu I||_F^2 = ||S||_F^2 - N * mu^2``,
        ``delta = clip((sum_k G_{kk}^2 / T^2 - ||S||_F^2 / T) / ||S - mu I||_F^2, 0, 1)``.
    """
    arr = np.asarray(ret_window, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"ret_window must be 2D (T, N), got shape {arr.shape}")
    T, N = arr.shape
    if T < 2 or N == 0:
        return LedoitWolfLowRank(
            R_centered=np.zeros((max(T, 1), N), dtype=np.float64),
            delta=1.0,
            mu=4e-4,
            T=max(T, 1),
            n_valid_stocks=0,
        )

    fin = np.isfinite(arr)
    counts = fin.sum(axis=0)
    valid_cols = counts >= int(min_periods)
    n_valid = int(valid_cols.sum())

    R = np.zeros((T, N), dtype=np.float64)
    if n_valid > 0:
        sub = arr[:, valid_cols]
        sub_fin = fin[:, valid_cols]
        sub_zero = np.where(sub_fin, sub, 0.0)
        means = sub_zero.sum(axis=0) / np.maximum(counts[valid_cols].astype(np.float64), 1.0)
        R[:, valid_cols] = np.where(sub_fin, sub - means[None, :], 0.0)

    G = R @ R.T
    trace_S = float(np.trace(G)) / float(T)
    mu = trace_S / float(N)
    if not math.isfinite(mu) or mu <= 1e-12:
        return LedoitWolfLowRank(
            R_centered=np.zeros((T, N), dtype=np.float64),
            delta=1.0,
            mu=4e-4,
            T=T,
            n_valid_stocks=n_valid,
        )

    norm_S_sq = float(np.sum(G * G)) / float(T * T)
    gamma_raw = norm_S_sq - float(N) * (mu * mu)
    diag_G = np.diag(G)
    phi_raw = (float(np.sum(diag_G * diag_G)) / float(T * T)) - (norm_S_sq / float(T))

    if not math.isfinite(gamma_raw) or gamma_raw <= 1e-18:
        delta = 1.0
    else:
        delta = float(np.clip(phi_raw / gamma_raw, 0.0, 1.0))

    return LedoitWolfLowRank(
        R_centered=R,
        delta=delta,
        mu=mu,
        T=T,
        n_valid_stocks=n_valid,
    )


def evaluate_lw_active_var_ann(
    lw: LedoitWolfLowRank,
    d: NDArray[np.float64],
    *,
    annualization_sessions: float = float(ANNUALIZATION_SESSIONS),
) -> float:
    """Evaluate exact annualized active variance ``252 * d^T Sigma_t d`` in :math:`O(T N)`."""
    d_vec = np.asarray(d, dtype=np.float64)
    y = lw.R_centered @ d_vec
    low_rank = ((1.0 - lw.delta) / float(lw.T)) * float(np.dot(y, y))
    diag_term = (lw.delta * lw.mu) * float(np.dot(d_vec, d_vec))
    return float(annualization_sessions * (low_rank + diag_term))


def materialize_dense_lw_cov(lw: LedoitWolfLowRank) -> NDArray[np.float64]:
    """Materialize full ``N x N`` dense Ledoit-Wolf covariance (for numerical verification)."""
    N = lw.R_centered.shape[1]
    S = (lw.R_centered.T @ lw.R_centered) / float(lw.T)
    return (1.0 - lw.delta) * S + (lw.delta * lw.mu) * np.eye(N, dtype=np.float64)
