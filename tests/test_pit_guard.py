"""Unit tests for strict PIT alignment, holdout isolation, and benchmark TR reconstruction."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_qp_showcase.pit_guard import (
    HoldoutIsolationError,
    align_pit_financial_panel,
    build_pit_benchmark_weights_and_tr,
    enforce_dev_date_cutoff,
    is_shsz_code,
)


def test_shsz_code_validation_rejects_bj_and_malformed() -> None:
    assert is_shsz_code("000001.SZ")
    assert is_shsz_code("600519.SH")
    assert not is_shsz_code("830799.BJ")
    assert not is_shsz_code("430047.BJ")
    assert not is_shsz_code("AAPL")


def test_holdout_isolation_guard_blocks_post_2024() -> None:
    assert enforce_dev_date_cutoff("2024-12-31") == pd.Timestamp("2024-12-31")
    with pytest.raises(HoldoutIsolationError):
        enforce_dev_date_cutoff("2025-01-02")
    assert enforce_dev_date_cutoff("2025-01-02", allow_holdout=True) == pd.Timestamp("2025-01-02")


def test_align_pit_financial_panel_zero_lookahead_and_restatement() -> None:
    cal = pd.bdate_range("2024-04-01", "2024-05-15")
    disclosures = pd.DataFrame(
        [
            # Annual report announced on 2024-04-10.
            {"ts_code": "000001.SZ", "end_date": "2023-12-31", "ann_date": "2024-04-10", "roe": 0.10},
            # Restatement for the same fiscal period announced on 2024-04-22.
            {"ts_code": "000001.SZ", "end_date": "2023-12-31", "ann_date": "2024-04-22", "roe": 0.12},
            # Q1 report announced on 2024-04-30.
            {"ts_code": "000001.SZ", "end_date": "2024-03-31", "ann_date": "2024-04-30", "roe": 0.04},
            # Post-cutoff disclosure must be dropped when allow_holdout=False.
            {"ts_code": "000001.SZ", "end_date": "2024-12-31", "ann_date": "2025-03-20", "roe": 0.99},
        ]
    )
    res = align_pit_financial_panel(disclosures, cal, ["000001.SZ"], value_col="roe")

    assert res.pit_max_lookahead_days == 0
    assert res.rows_dropped_post_cutoff == 1
    # Before 2024-04-10: strictly NaN (zero lookahead).
    assert np.isnan(res.values.loc[pd.Timestamp("2024-04-09"), "000001.SZ"])
    # On 2024-04-10: initial annual report becomes visible.
    assert res.values.loc[pd.Timestamp("2024-04-10"), "000001.SZ"] == pytest.approx(0.10)
    # On 2024-04-22: restatement takes effect without leaking backward.
    assert res.values.loc[pd.Timestamp("2024-04-19"), "000001.SZ"] == pytest.approx(0.10)
    assert res.values.loc[pd.Timestamp("2024-04-22"), "000001.SZ"] == pytest.approx(0.12)
    # On 2024-04-30: newer fiscal period supersedes.
    assert res.values.loc[pd.Timestamp("2024-04-30"), "000001.SZ"] == pytest.approx(0.04)


def test_pit_benchmark_tr_strictly_causal_and_captures_dividend_spread() -> None:
    cal = pd.bdate_range("2024-01-02", periods=10)
    symbols = ["600001.SH", "000001.SZ"]

    # Snapshot dated 2024-01-02 should only be visible strictly AFTER 2024-01-02 (from 2024-01-03).
    snaps = pd.DataFrame(
        [
            {"snapshot_date": "2024-01-02", "ts_code": "600001.SH", "weight": 60.0},
            {"snapshot_date": "2024-01-02", "ts_code": "000001.SZ", "weight": 40.0},
        ]
    )
    ret_ex = np.full((10, 2), 0.005)
    div = np.zeros((10, 2))
    div[5, 0] = 0.02  # 2% dividend on 600001.SH on day 5

    post_adj_close = pd.DataFrame(10.0 * np.cumprod(1.0 + ret_ex + div, axis=0), index=cal, columns=symbols)
    price_idx = pd.Series(1000.0 * np.cumprod(1.0 + 0.005 * np.ones(10)), index=cal)

    res = build_pit_benchmark_weights_and_tr(
        "000852.SH", snaps, price_idx, post_adj_close, cal
    )

    assert res.audit["pit_max_lookahead_days"] == 0
    assert res.weights_start_of_day.index[0] == cal[1]
    assert np.allclose(res.weights_start_of_day.sum(axis=1), 1.0)
    assert np.allclose(res.weights_eod.sum(axis=1), 1.0)
    # On the ex-dividend day (cal[5]), TR exceeds Price Index by 0.60 * 0.02 = 0.012.
    diff_ex_div = (
        res.daily_returns.loc[cal[5], "tr_close_ret"]
        - res.daily_returns.loc[cal[5], "price_idx_ret"]
    )
    assert diff_ex_div == pytest.approx(0.012, abs=1e-6)
    assert res.audit["annualized_dividend_spread"] > 0.0
