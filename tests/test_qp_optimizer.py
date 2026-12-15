"""Unit tests for benchmark-anchored convex QP optimizer & 5-tier relaxation ladder."""
from __future__ import annotations

import numpy as np
import pytest

from quant_qp_showcase.qp_optimizer import (
    DEFAULT_STYLE_BANDS_UNIT,
    DEFAULT_TARGET_STOCK_WEIGHT,
    solve_single_date_qp,
)
from quant_qp_showcase.risk_model import compute_ledoit_wolf_low_rank


def _make_qp_inputs(n_stocks: int = 120, seed: int = 11) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    ret_win = rng.normal(0.0, 0.018, size=(120, n_stocks))
    lw = compute_ledoit_wolf_low_rank(ret_win, min_periods=20)

    w_b_unit = rng.dirichlet(np.ones(n_stocks) * 2.0)
    target_w = DEFAULT_TARGET_STOCK_WEIGHT
    w_b = w_b_unit * target_w
    w_prev = w_b.copy()

    X_styles = rng.normal(0.0, 1.0, size=(8, n_stocks))
    X_styles = (X_styles - X_styles.mean(axis=1, keepdims=True)) / X_styles.std(
        axis=1, ddof=1, keepdims=True
    )
    style_bands = np.array(list(DEFAULT_STYLE_BANDS_UNIT.values())) * target_w
    alpha_raw = rng.normal(0.0, 1.0, size=n_stocks) + 0.8 * X_styles[0]

    return {
        "alpha_raw": alpha_raw,
        "w_b": w_b,
        "w_prev": w_prev,
        "lw": lw,
        "X_styles": X_styles,
        "style_bands": style_bands,
        "target_w": target_w,
    }


def test_qp_tier0_optimal_respects_budget_caps_and_8dim_style_boxes() -> None:
    inp = _make_qp_inputs(n_stocks=120, seed=11)
    N = 120
    res = solve_single_date_qp(
        alpha_raw=inp["alpha_raw"],  # type: ignore[arg-type]
        w_b=inp["w_b"],  # type: ignore[arg-type]
        w_prev=inp["w_prev"],  # type: ignore[arg-type]
        lw=inp["lw"],  # type: ignore[arg-type]
        X_styles=inp["X_styles"],  # type: ignore[arg-type]
        style_bands=inp["style_bands"],  # type: ignore[arg-type]
        is_constituent=np.ones(N, dtype=bool),
        is_unbuyable=np.zeros(N, dtype=bool),
        is_unsellable=np.zeros(N, dtype=bool),
        active_cap=0.02,
        abs_cap=0.04,
        constituent_floor=1.0,
    )

    assert res.tier == "tier0_optimal"
    assert float(res.weights.sum()) == pytest.approx(DEFAULT_TARGET_STOCK_WEIGHT, abs=1e-6)
    assert float(res.weights.min()) >= -1e-9
    assert float(res.weights.max()) <= 0.04 + 1e-4
    assert res.constituent_weight_share == pytest.approx(1.0, abs=1e-6)

    # Every single style exposure must stay within its pre-registered band.
    d = res.weights - inp["w_b"]  # type: ignore[operator]
    active_styles = np.abs(inp["X_styles"] @ d)  # type: ignore[operator]
    assert np.all(active_styles <= inp["style_bands"] + 1e-3)


def test_qp_enforces_causal_unbuyable_and_unsellable_locks() -> None:
    inp = _make_qp_inputs(n_stocks=100, seed=19)
    N = 100
    w_prev = inp["w_prev"].copy()  # type: ignore[union-attr]
    alpha_raw = inp["alpha_raw"].copy()  # type: ignore[union-attr]

    # Force stock 0 to have huge alpha but be limit-up (unbuyable) -> cannot increase weight.
    alpha_raw[0] = 5.0
    is_unbuy = np.zeros(N, dtype=bool)
    is_unbuy[0] = True

    # Force stock 1 to have terrible alpha but be limit-down held (unsellable) -> cannot decrease weight.
    alpha_raw[1] = -5.0
    is_unsell = np.zeros(N, dtype=bool)
    is_unsell[1] = True

    res = solve_single_date_qp(
        alpha_raw=alpha_raw,
        w_b=inp["w_b"],  # type: ignore[arg-type]
        w_prev=w_prev,
        lw=inp["lw"],  # type: ignore[arg-type]
        X_styles=inp["X_styles"],  # type: ignore[arg-type]
        style_bands=inp["style_bands"],  # type: ignore[arg-type]
        is_constituent=np.ones(N, dtype=bool),
        is_unbuyable=is_unbuy,
        is_unsellable=is_unsell,
        active_cap=0.025,
        abs_cap=0.05,
        constituent_floor=1.0,
    )

    assert res.tier == "tier0_optimal"
    assert res.weights[0] <= w_prev[0] + 1e-4
    assert res.weights[1] >= w_prev[1] - 1e-4


def test_qp_relaxation_ladder_triggers_cleanly_under_infeasible_tier0() -> None:
    inp = _make_qp_inputs(n_stocks=80, seed=23)
    N = 80
    # Construct impossible Tier-0 lock: all stocks unbuyable while w_prev sums to only 0.50 (< 0.95).
    w_prev_short = inp["w_b"] * 0.5  # type: ignore[operator]
    res = solve_single_date_qp(
        alpha_raw=inp["alpha_raw"],  # type: ignore[arg-type]
        w_b=inp["w_b"],  # type: ignore[arg-type]
        w_prev=w_prev_short,
        lw=inp["lw"],  # type: ignore[arg-type]
        X_styles=inp["X_styles"],  # type: ignore[arg-type]
        style_bands=inp["style_bands"],  # type: ignore[arg-type]
        is_constituent=np.ones(N, dtype=bool),
        is_unbuyable=np.ones(N, dtype=bool),
        is_unsellable=np.zeros(N, dtype=bool),
        active_cap=0.03,
        abs_cap=0.06,
        constituent_floor=1.0,
    )

    # Tier 4 fallback still yields a valid normalized 0.95-invested portfolio.
    assert res.tier == "tier4_hold_prev_or_bench"
    assert float(res.weights.sum()) == pytest.approx(DEFAULT_TARGET_STOCK_WEIGHT, abs=1e-6)
