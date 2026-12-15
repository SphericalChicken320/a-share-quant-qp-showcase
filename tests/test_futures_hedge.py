"""Unit tests for dual-benchmark market-neutral futures hedge accounting."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_qp_showcase.futures_hedge import (
    compute_breakeven_discounts,
    compute_neutral_daily_returns,
    compute_return_metrics,
    evaluate_futures_hedge_grid,
)


def test_margin_capital_divisor_and_residual_beta_zero() -> None:
    rng = np.random.default_rng(101)
    n = 500
    idx_ret = rng.normal(0.0002, 0.015, size=n)
    alpha = rng.normal(0.0005, 0.003, size=n)
    # 95% long portfolio with exact 0.95 index beta + uncorrelated alpha.
    long_ret = 0.95 * idx_ret + alpha

    neutral_0 = compute_neutral_daily_returns(
        long_ret, idx_ret, discount_ann=0.0, hedge_ratio=0.95, margin_rate=0.15
    )
    # Capital divisor K = 1 + 0.15 * 0.95 = 1.1425.
    expected = alpha / 1.1425
    assert np.allclose(neutral_0, expected, atol=1e-12)

    m = compute_return_metrics(neutral_0, idx_ret=idx_ret)
    assert abs(float(m["residual_beta_vs_index"])) < 0.05


def test_exact_breakeven_discounts_satisfy_ann_return_0_and_sharpe_1() -> None:
    rng = np.random.default_rng(202)
    n = 756
    idx_ret = rng.normal(0.0001, 0.014, size=n)
    alpha = rng.normal(0.00055, 0.0032, size=n)
    long_ret = 0.95 * idx_ret + alpha

    be = compute_breakeven_discounts(long_ret, idx_ret, hedge_ratio=0.95, margin_rate=0.15)
    d_zero = be["discount_for_ann_return_0pct"]
    d_sh1 = be["discount_for_sharpe_1p0"]
    d_sh0 = be["discount_for_sharpe_0p0"]

    assert d_zero is not None and d_sh1 is not None and d_sh0 is not None
    assert d_zero > d_sh1 > 0.0

    # Plugging d_zero back in must produce 0.0000% annualized return.
    r_zero = compute_neutral_daily_returns(long_ret, idx_ret, discount_ann=d_zero)
    m_zero = compute_return_metrics(r_zero, idx_ret=idx_ret)
    assert float(m_zero["annual_return"]) == pytest.approx(0.0, abs=1e-4)

    # Plugging d_sh1 back in must produce Sharpe == 1.0000.
    r_sh1 = compute_neutral_daily_returns(long_ret, idx_ret, discount_ann=d_sh1)
    m_sh1 = compute_return_metrics(r_sh1, idx_ret=idx_ret)
    assert float(m_sh1["sharpe"]) == pytest.approx(1.0, abs=1e-3)


def test_evaluate_futures_hedge_grid_monotone_in_discount() -> None:
    rng = np.random.default_rng(303)
    dates = pd.bdate_range("2022-01-04", periods=300)
    idx_ret = rng.normal(0.0, 0.013, size=300)
    long_ret = 0.95 * idx_ret + rng.normal(0.00045, 0.0028, size=300)

    out = evaluate_futures_hedge_grid(
        dates,
        long_ret,
        idx_ret,
        discount_grid=(0.00, 0.04, 0.06, 0.08),
        stress_windows={"2022_h1": ("2022-01-01", "2022-06-30")},
    )
    assert out["capital_divisor"] == pytest.approx(1.1425, abs=1e-6)
    sharpes = [out["by_discount"][k]["sharpe"] for k in ("0pct", "4pct", "6pct", "8pct")]
    assert sharpes == sorted(sharpes, reverse=True)
    assert "2022_h1" in out["by_discount"]["4pct"]["stress_windows"]
