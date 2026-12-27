"""Unit tests for Layer 2 signal evaluation, decay, monotonicity & purged walk-forward splits."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quant_qp_showcase.signal_eval import (
    compute_daily_rank_ic,
    compute_forward_returns,
    compute_ic_decay_and_autocorr,
    compute_quantile_monotonicity,
    generate_purged_walk_forward_splits,
    theoretical_blend_ir,
)


def _make_ar1_signal_and_prices(
    n_sessions: int = 160,
    n_stocks: int = 80,
    phi: float = 0.85,
    seed: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-03", periods=n_sessions)
    cols = [f"{600000 + i:06d}.SH" for i in range(n_stocks)]

    sig = np.zeros((n_sessions, n_stocks), dtype=np.float64)
    rets = np.zeros((n_sessions, n_stocks), dtype=np.float64)
    for t in range(n_sessions):
        if t == 0:
            sig[t] = rng.normal(0.0, 1.0, size=n_stocks)
        else:
            sig[t] = phi * sig[t - 1] + math.sqrt(1.0 - phi**2) * rng.normal(0.0, 1.0, size=n_stocks)
            rets[t] = 0.0025 * sig[t - 1] + rng.normal(0.0, 0.015, size=n_stocks)

    close = pd.DataFrame(10.0 * np.cumprod(1.0 + rets, axis=0), index=dates, columns=cols)
    signal_df = pd.DataFrame(sig, index=dates, columns=cols)
    return signal_df, close


def test_daily_rank_ic_detects_positive_signal_and_sign_symmetry() -> None:
    sig, close = _make_ar1_signal_and_prices()
    fwd5 = compute_forward_returns(close, horizon=5)

    pos_audit = compute_daily_rank_ic(sig, fwd5, horizon=5)
    neg_audit = compute_daily_rank_ic(-sig, fwd5, horizon=5)

    assert pos_audit.n_days == len(close) - 5
    assert pos_audit.mean_ic > 0.10
    assert pos_audit.nw_t_stat > 5.0
    assert pos_audit.nw_vif > 1.0
    assert pos_audit.mean_ic == pytest.approx(-neg_audit.mean_ic, abs=1e-12)
    assert pos_audit.nw_t_stat == pytest.approx(-neg_audit.nw_t_stat, abs=1e-12)


def test_ic_decay_and_autocorr_half_life_matches_ar1_theory() -> None:
    phi = 0.85
    sig, close = _make_ar1_signal_and_prices(n_sessions=220, n_stocks=90, phi=phi, seed=11)
    res = compute_ic_decay_and_autocorr(
        sig,
        close,
        horizons=(1, 5, 10),
        autocorr_lags=(1, 5, 10),
    )

    assert res["ic_decay"][1]["mean_ic"] > 0.05
    assert res["ic_decay"][5]["mean_ic"] > 0.05
    assert res["rank_autocorr"][1] > res["rank_autocorr"][5] > res["rank_autocorr"][10] > 0.0
    # Theoretical AR(1) half-life: ln(0.5) / ln(0.85) ~= 4.265 sessions
    assert 3.0 <= res["autocorr_half_life_sessions"] <= 6.0


def test_quantile_monotonicity_separates_linear_from_inverted_u() -> None:
    rng = np.random.default_rng(21)
    dates = pd.bdate_range("2024-01-02", periods=60)
    cols = [f"{i + 1:06d}.SZ" for i in range(100)]
    sig = pd.DataFrame(rng.normal(0.0, 1.0, size=(60, 100)), index=dates, columns=cols)

    fwd_linear = 0.005 * sig + rng.normal(0.0, 0.003, size=(60, 100))
    # Inverted-U (tail hook): high extreme values lose money -> non-monotonic.
    fwd_hook = -0.006 * (sig ** 2) + rng.normal(0.0, 0.003, size=(60, 100))

    prof_lin = compute_quantile_monotonicity(sig, fwd_linear, n_quantiles=5)
    prof_hook = compute_quantile_monotonicity(sig, fwd_hook, n_quantiles=5)

    assert prof_lin.spearman_monotonicity == pytest.approx(1.0, abs=1e-12)
    assert prof_lin.top_bottom_spread > 0.01
    assert abs(prof_hook.spearman_monotonicity) < 0.5


def test_purged_walk_forward_splits_enforce_strict_causal_gap() -> None:
    dates = pd.bdate_range("2020-01-02", periods=400)
    rolling = generate_purged_walk_forward_splits(
        dates,
        train_sessions=120,
        val_sessions=40,
        purge_gap_sessions=5,
        embargo_sessions=5,
        expanding=False,
    )
    expanding = generate_purged_walk_forward_splits(
        dates,
        train_sessions=120,
        val_sessions=40,
        purge_gap_sessions=5,
        expanding=True,
    )

    assert len(rolling) >= 4
    date_to_pos = {dt: i for i, dt in enumerate(dates)}
    for sp in rolling:
        tr_end_i = date_to_pos[sp.train_end]
        val_start_i = date_to_pos[sp.val_start]
        assert val_start_i - tr_end_i == 6  # strictly > purge_gap_sessions=5
        assert date_to_pos[sp.train_end] - date_to_pos[sp.train_start] + 1 == 120
        assert date_to_pos[sp.val_end] - date_to_pos[sp.val_start] + 1 == 40

    assert expanding[0].train_start == expanding[-1].train_start == dates[0]
    assert expanding[-1].train_end > expanding[0].train_end


def test_theoretical_blend_ir_matches_closed_form() -> None:
    # Two identical IR=1.5 streams at zero correlation -> sqrt(2) * 1.5
    assert theoretical_blend_ir(1.5, 1.5, 0.0) == pytest.approx(1.5 * math.sqrt(2.0), abs=1e-12)
    # Perfect correlation -> no diversification gain
    assert theoretical_blend_ir(1.5, 1.5, 1.0) == pytest.approx(1.5, abs=1e-12)
    # Low correlation ~0.25 with IR_a=1.8, IR_b=1.8 -> 1.8 / sqrt(0.625) ~= 2.2768
    assert theoretical_blend_ir(1.8, 1.8, 0.25) == pytest.approx(1.8 / math.sqrt(0.625), abs=1e-12)
