"""Dual-Benchmark Market-Neutral Index Futures Hedging & Discount Stress Evaluator.

Accounting convention (dual-benchmark separation):
- Long active alpha is benchmarked against dividend-inclusive Total Return (TR).
- Short index-futures hedge (IM / IC) settles against the spot Price Index, because
  index futures basis/discount already embeds expected dividend drag:

.. code-block:: text

    r_neutral(t) = (r_long(t) - h * r_idx_price(t) - h * d_ann / 252) / (1 + m * h)

Default parameters:
- ``h = 0.95`` (equity invested weight matched by short futures notional)
- ``m = 0.15`` (futures margin ratio) -> capital dilution divisor ``K = 1 + m * h = 1.1425``
- ``discount_grid = (0.00, 0.04, 0.06, 0.08)`` (annualized futures discount stress test)
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
import pandas as pd

from .pit_guard import ANNUALIZATION_SESSIONS

DEFAULT_HEDGE_RATIO: float = 0.95
DEFAULT_MARGIN_RATE: float = 0.15
DEFAULT_DISCOUNT_GRID: tuple[float, ...] = (0.00, 0.04, 0.06, 0.08)


def discount_key(discount_ann: float) -> str:
    """Stable key for an annualized futures discount level (e.g. ``0.04 -> '4pct'``)."""
    pct = float(discount_ann) * 100.0
    if abs(pct - round(pct)) < 1e-9:
        return f"{int(round(pct))}pct"
    return f"{pct:.2f}pct".replace(".", "p")


def _r(value: float | None, digits: int = 6) -> float | None:
    if value is None or not math.isfinite(float(value)):
        return None
    return round(float(value), digits)


def _sample_std(values: NDArray[np.float64]) -> float:
    if len(values) < 2:
        return float("nan")
    if float(np.ptp(values)) == 0.0:
        return 0.0
    return float(np.std(values, ddof=1))


def compute_neutral_daily_returns(
    long_ret: NDArray[np.float64] | Sequence[float],
    idx_price_ret: NDArray[np.float64] | Sequence[float],
    *,
    discount_ann: float,
    hedge_ratio: float = DEFAULT_HEDGE_RATIO,
    margin_rate: float = DEFAULT_MARGIN_RATE,
    annualization_sessions: float = float(ANNUALIZATION_SESSIONS),
) -> NDArray[np.float64]:
    """Compute margin-adjusted market-neutral daily net returns."""
    p = np.asarray(long_ret, dtype=np.float64)
    b = np.asarray(idx_price_ret, dtype=np.float64)
    if p.shape != b.shape:
        raise ValueError(f"shape mismatch: long_ret {p.shape} vs idx_price_ret {b.shape}")
    if not math.isfinite(discount_ann):
        raise ValueError(f"discount_ann must be finite, got {discount_ann!r}")
    if not math.isfinite(hedge_ratio) or hedge_ratio < 0.0:
        raise ValueError(f"hedge_ratio must be non-negative finite, got {hedge_ratio!r}")
    if not math.isfinite(margin_rate) or margin_rate < 0.0:
        raise ValueError(f"margin_rate must be non-negative finite, got {margin_rate!r}")
    if not math.isfinite(annualization_sessions) or annualization_sessions <= 0.0:
        raise ValueError(f"annualization_sessions must be positive finite, got {annualization_sessions!r}")
    capital_divisor = 1.0 + float(margin_rate) * float(hedge_ratio)
    daily_discount_drag = float(hedge_ratio) * (float(discount_ann) / float(annualization_sessions))
    return (p - float(hedge_ratio) * b - daily_discount_drag) / capital_divisor


def compute_nav_and_drawdown(
    daily_returns: NDArray[np.float64] | Sequence[float],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(nav_live, drawdown_live)`` where ``drawdown_live <= 0`` includes initial ``1.0`` peak."""
    r = np.asarray(daily_returns, dtype=np.float64)
    if len(r) == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    nav_live = np.cumprod(1.0 + r)
    nav_with_anchor = np.r_[1.0, nav_live]
    peaks = np.maximum.accumulate(nav_with_anchor)[1:]
    dd_live = nav_live / np.maximum(peaks, 1e-15) - 1.0
    return nav_live, dd_live


def compute_ols_beta_and_corr(
    y: NDArray[np.float64] | Sequence[float],
    x: NDArray[np.float64] | Sequence[float],
) -> tuple[float | None, float | None]:
    """Sample OLS slope ``Cov(y, x) / Var(x)`` and Pearson correlation."""
    yy = np.asarray(y, dtype=np.float64)
    xx = np.asarray(x, dtype=np.float64)
    if len(yy) < 2 or len(xx) != len(yy):
        return None, None
    vx = float(np.var(xx, ddof=1))
    if not math.isfinite(vx) or vx <= 1e-18:
        return None, None
    cov = float(np.cov(yy, xx, ddof=1)[0, 1])
    beta = cov / vx
    sy = _sample_std(yy)
    sx = math.sqrt(vx)
    corr = (cov / (sy * sx)) if (math.isfinite(sy) and sy > 1e-18 and sx > 1e-18) else None
    return (beta if math.isfinite(beta) else None), (
        corr if (corr is not None and math.isfinite(corr)) else None
    )


def compute_return_metrics(
    daily_returns: NDArray[np.float64] | Sequence[float],
    idx_ret: NDArray[np.float64] | Sequence[float] | None = None,
    *,
    annualization_sessions: float = float(ANNUALIZATION_SESSIONS),
) -> dict[str, Any]:
    """Compute annualized return, volatility, ``rf=0`` Sharpe, MaxDD, Calmar, and residual Beta."""
    r = np.asarray(daily_returns, dtype=np.float64)
    n = len(r)
    if n == 0:
        return {
            "sessions": 0,
            "total_return": None,
            "annual_return": None,
            "annual_volatility": None,
            "sharpe": None,
            "max_drawdown": None,
            "calmar": None,
            "residual_beta_vs_index": None,
            "residual_corr_vs_index": None,
        }

    nav_live, dd_live = compute_nav_and_drawdown(r)
    gross = float(nav_live[-1])
    total_ret = gross - 1.0
    ann_ret: float | None = (
        math.expm1(math.log(gross) * float(annualization_sessions) / float(n))
        if (math.isfinite(gross) and gross > 0.0)
        else None
    )

    mdd = float(-np.min(np.r_[0.0, dd_live]))
    daily_std = _sample_std(r)
    sqrt_ann = math.sqrt(float(annualization_sessions))
    ann_vol = (daily_std * sqrt_ann) if math.isfinite(daily_std) else None
    sharpe = (
        (sqrt_ann * float(np.mean(r)) / daily_std)
        if (math.isfinite(daily_std) and daily_std > 1e-15)
        else None
    )
    calmar = (
        (ann_ret / mdd)
        if (ann_ret is not None and math.isfinite(mdd) and mdd > 1e-12)
        else None
    )

    beta, corr = (
        compute_ols_beta_and_corr(r, idx_ret) if idx_ret is not None else (None, None)
    )
    return {
        "sessions": int(n),
        "total_return": _r(total_ret, 6),
        "annual_return": _r(ann_ret, 6),
        "annual_volatility": _r(ann_vol, 6),
        "sharpe": _r(sharpe, 4),
        "max_drawdown": _r(mdd, 6),
        "calmar": _r(calmar, 4),
        "residual_beta_vs_index": _r(beta, 4),
        "residual_corr_vs_index": _r(corr, 4),
    }


def compute_breakeven_discounts(
    long_ret: NDArray[np.float64] | Sequence[float],
    idx_price_ret: NDArray[np.float64] | Sequence[float],
    *,
    hedge_ratio: float = DEFAULT_HEDGE_RATIO,
    margin_rate: float = DEFAULT_MARGIN_RATE,
    annualization_sessions: float = float(ANNUALIZATION_SESSIONS),
) -> dict[str, float | None]:
    """Solve exact annualized futures discounts for ``AnnRet=0%``, ``Sharpe=1.0``, and ``Sharpe=0.0``."""
    if hedge_ratio <= 0.0:
        return {
            "discount_for_ann_return_0pct": None,
            "discount_for_sharpe_1p0": None,
            "discount_for_sharpe_0p0": None,
        }
    r0 = compute_neutral_daily_returns(
        long_ret,
        idx_price_ret,
        discount_ann=0.0,
        hedge_ratio=hedge_ratio,
        margin_rate=margin_rate,
        annualization_sessions=annualization_sessions,
    )
    if len(r0) < 2:
        return {
            "discount_for_ann_return_0pct": None,
            "discount_for_sharpe_1p0": None,
            "discount_for_sharpe_0p0": None,
        }

    capital_divisor = 1.0 + float(margin_rate) * float(hedge_ratio)
    daily_std = _sample_std(r0)
    mean_r0 = float(np.mean(r0))
    sqrt_ann = math.sqrt(float(annualization_sessions))

    scale = float(annualization_sessions) * capital_divisor / float(hedge_ratio)
    if math.isfinite(daily_std) and daily_std > 1e-15:
        d_sharpe_1: float | None = (mean_r0 - 1.0 * daily_std / sqrt_ann) * scale
        d_sharpe_0: float | None = mean_r0 * scale
    else:
        d_sharpe_1 = None
        d_sharpe_0 = None

    # Exact compounding breakeven via bisection on sum(log(1 + r0 - d / scale)) == 0.
    min_gross = float(np.min(1.0 + r0))
    if not math.isfinite(min_gross) or min_gross <= 0.0:
        d_ann_zero: float | None = None
    else:
        d_max_feasible = min_gross * scale * 0.999999

        def log_gross(d_val: float) -> float:
            step = 1.0 + r0 - d_val / scale
            if bool(np.any(step <= 0.0)):
                return -1e30
            return float(np.sum(np.log(step)))

        lo = -1.0
        hi = min(1.0, d_max_feasible)
        while log_gross(lo) < 0.0 and lo > -50.0:
            lo *= 2.0
        while log_gross(hi) > 0.0 and hi < d_max_feasible:
            hi = min(d_max_feasible, hi * 2.0 if hi > 0.0 else 0.5)
            if abs(hi - d_max_feasible) < 1e-12:
                break

        if log_gross(lo) >= 0.0 >= log_gross(hi):
            for _ in range(100):
                mid = 0.5 * (lo + hi)
                if log_gross(mid) > 0.0:
                    lo = mid
                else:
                    hi = mid
                if abs(hi - lo) < 1e-12:
                    break
            d_ann_zero = 0.5 * (lo + hi)
        elif abs(log_gross(0.0)) < 1e-12:
            d_ann_zero = 0.0
        else:
            d_ann_zero = None

    return {
        "discount_for_ann_return_0pct": _r(d_ann_zero, 6),
        "discount_for_sharpe_1p0": _r(d_sharpe_1, 6),
        "discount_for_sharpe_0p0": _r(d_sharpe_0, 6),
    }


def evaluate_stress_windows(
    dates: pd.DatetimeIndex,
    neutral_ret: NDArray[np.float64],
    long_ret: NDArray[np.float64],
    idx_price_ret: NDArray[np.float64],
    tr_ret: NDArray[np.float64] | None,
    stress_windows: Mapping[str, tuple[str, str]],
) -> dict[str, dict[str, Any]]:
    """Compute cumulative return and max drawdown over predefined crisis stress windows."""
    out: dict[str, dict[str, Any]] = {}
    for label, (s_str, e_str) in stress_windows.items():
        mask = (dates >= pd.Timestamp(s_str)) & (dates <= pd.Timestamp(e_str))
        if not bool(np.any(mask)):
            continue
        sub_dates = dates[mask]
        nr = neutral_ret[mask]
        lr = long_ret[mask]
        ir = idx_price_ret[mask]

        n_nav, n_dd = compute_nav_and_drawdown(nr)
        l_nav, l_dd = compute_nav_and_drawdown(lr)
        i_nav, i_dd = compute_nav_and_drawdown(ir)

        entry: dict[str, Any] = {
            "sessions": int(len(sub_dates)),
            "start_date": pd.Timestamp(sub_dates[0]).strftime("%Y-%m-%d"),
            "end_date": pd.Timestamp(sub_dates[-1]).strftime("%Y-%m-%d"),
            "neutral_cum_return": _r(float(n_nav[-1] - 1.0), 6),
            "neutral_max_drawdown": _r(float(-np.min(np.r_[0.0, n_dd])), 6),
            "long_cum_return": _r(float(l_nav[-1] - 1.0), 6),
            "long_max_drawdown": _r(float(-np.min(np.r_[0.0, l_dd])), 6),
            "index_price_cum_return": _r(float(i_nav[-1] - 1.0), 6),
            "index_price_max_drawdown": _r(float(-np.min(np.r_[0.0, i_dd])), 6),
        }

        if tr_ret is not None:
            tr = tr_ret[mask]
            t_nav, _ = compute_nav_and_drawdown(tr)
            rel_ret = (1.0 + lr) / np.maximum(1.0 + tr, 1e-12) - 1.0
            _, ex_dd = compute_nav_and_drawdown(rel_ret)
            entry["tr_cum_return"] = _r(float(t_nav[-1] - 1.0), 6)
            entry["excess_vs_tr_cum_return"] = _r(float(l_nav[-1] - t_nav[-1]), 6)
            entry["excess_vs_tr_max_drawdown"] = _r(float(-np.min(np.r_[0.0, ex_dd])), 6)

        out[label] = entry
    return out


def evaluate_futures_hedge_grid(
    dates: pd.DatetimeIndex,
    long_ret: NDArray[np.float64] | Sequence[float],
    idx_price_ret: NDArray[np.float64] | Sequence[float],
    *,
    tr_ret: NDArray[np.float64] | Sequence[float] | None = None,
    discount_grid: Sequence[float] = DEFAULT_DISCOUNT_GRID,
    hedge_ratio: float = DEFAULT_HEDGE_RATIO,
    margin_rate: float = DEFAULT_MARGIN_RATE,
    stress_windows: Mapping[str, tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Evaluate market-neutral metrics across an annualized futures discount grid."""
    lr = np.asarray(long_ret, dtype=np.float64)
    ir = np.asarray(idx_price_ret, dtype=np.float64)
    tr = np.asarray(tr_ret, dtype=np.float64) if tr_ret is not None else None
    by_discount: dict[str, Any] = {}
    for d_ann in discount_grid:
        nr = compute_neutral_daily_returns(
            lr,
            ir,
            discount_ann=float(d_ann),
            hedge_ratio=hedge_ratio,
            margin_rate=margin_rate,
        )
        entry = compute_return_metrics(nr, idx_ret=ir)
        if stress_windows:
            entry["stress_windows"] = evaluate_stress_windows(
                dates, nr, lr, ir, tr, stress_windows
            )
        by_discount[discount_key(float(d_ann))] = entry

    return {
        "hedge_ratio": float(hedge_ratio),
        "margin_rate": float(margin_rate),
        "capital_divisor": round(1.0 + float(margin_rate) * float(hedge_ratio), 6),
        "breakeven_discounts": compute_breakeven_discounts(
            lr, ir, hedge_ratio=hedge_ratio, margin_rate=margin_rate
        ),
        "by_discount": by_discount,
    }
