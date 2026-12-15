"""Benchmark-Anchored Zero-Tuning Convex QP Portfolio Optimizer.

Solves the pre-registered active index-enhancement problem at each rebalance date:

.. code-block:: text

    max_w  alpha_ann^T w
           - (gamma_risk / 2) * 252 * (w - w_b)^T Sigma_LW (w - w_b)
           - lambda_turn * ||w - w_prev||_1

subject to:
- Invested equity budget ``sum(w) == target_w`` (default ``0.95``; 5% cash buffer).
- Active & absolute single-stock box bounds around benchmark weight ``w_b``.
- Strictly causal tradability locks:
  - Unbuyable (limit-up / suspended / ineligible): ``w_i <= min(ub_i, w_prev_i)``
  - Unsellable (limit-down / suspended held position): ``w_i >= w_prev_i``
- Constituent weight floor (``1.0`` for 100% in-index or ``0.80`` for >=80% in-index).
- 8-dimensional strictly PIT Lite-Barra style box constraints:
  ``|X (w - w_b)| <= target_w * style_bands`` (core styles ``+-0.25 sigma``,
  secondary styles ``+-0.35 sigma``).

Uses exact :math:`O(T^2 N)` auxiliary-variable low-rank decomposition
``y = R_centered (w - w_b)`` inside CVXPY with ``CLARABEL`` (QDLDL) primary and
``OSQP`` fallback, backed by a deterministic 5-tier feasibility relaxation ladder.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Literal

import cvxpy as cp
import numpy as np
from numpy.typing import NDArray

from .pit_guard import ANNUALIZATION_SESSIONS
from .risk_model import LedoitWolfLowRank, evaluate_lw_active_var_ann

DEFAULT_TARGET_STOCK_WEIGHT: float = 0.95
DEFAULT_ALPHA_SCALE: float = 0.05
DEFAULT_GAMMA_RISK: float = 5.0
DEFAULT_LAMBDA_TURN: float = 0.015

DEFAULT_STYLE_BANDS_UNIT: dict[str, float] = {
    "Size_Large": 0.25,
    "Beta120": 0.25,
    "Vol60": 0.25,
    "Liq_High": 0.25,
    "Value_BP": 0.35,
    "Mom120": 0.35,
    "Rev20": 0.35,
    "DivYield": 0.35,
}

BENCHMARK_STOCK_BOUNDS: dict[str, dict[str, float]] = {
    "000852.SH": {"active_cap": 0.008, "abs_cap": 0.015, "non_con_cap": 0.008},
    "000905.SH": {"active_cap": 0.012, "abs_cap": 0.025, "non_con_cap": 0.012},
}

SolveTier = Literal[
    "tier0_optimal",
    "tier1_relaxed_lock",
    "tier2_relaxed_style",
    "tier3_soft_style_slack",
    "tier4_hold_prev_or_bench",
]


@dataclass(frozen=True)
class BenchmarkQpSpec:
    """Pre-registered declarative specification for a benchmark-anchored QP sleeve."""

    arm_id: str
    index_code: str = "000852.SH"
    constituent_floor: float = 1.0
    target_stock_weight: float = DEFAULT_TARGET_STOCK_WEIGHT
    alpha_scale: float = DEFAULT_ALPHA_SCALE
    gamma_risk: float = DEFAULT_GAMMA_RISK
    lambda_turn: float = DEFAULT_LAMBDA_TURN

    def __post_init__(self) -> None:
        if not self.arm_id.strip():
            raise ValueError("arm_id must be non-empty")
        if self.index_code not in BENCHMARK_STOCK_BOUNDS:
            raise ValueError(f"Unsupported index_code={self.index_code!r}")
        if not (0.0 <= self.constituent_floor <= 1.0):
            raise ValueError(f"constituent_floor must be in [0, 1], got {self.constituent_floor!r}")
        if not (0.0 < self.target_stock_weight <= 1.0):
            raise ValueError(f"target_stock_weight must be in (0, 1], got {self.target_stock_weight!r}")
        if self.alpha_scale < 0.0 or self.gamma_risk < 0.0 or self.lambda_turn < 0.0:
            raise ValueError("alpha_scale, gamma_risk, lambda_turn must be non-negative")


@dataclass(frozen=True)
class SingleDateSolveResult:
    """Single rebalance date QP solve output and full feasibility/risk diagnostics."""

    weights: NDArray[np.float64]  # sums strictly to target_stock_weight (default 0.95)
    tier: SolveTier
    solver_used: str
    cvxpy_status: str
    solve_ms: float
    lw_delta: float
    lw_mu: float
    predicted_te_ann: float
    planned_one_way_turnover: float
    max_active_style_unit: float
    n_holdings: int
    constituent_weight_share: float


def standardize_candidate_alpha(
    raw_alpha: NDArray[np.float64],
    *,
    clip_sigma: float = 3.0,
) -> NDArray[np.float64]:
    """Cross-sectionally standardize alpha (mean=0, std=1, winsorized ``+/-clip_sigma``)."""
    arr = np.asarray(raw_alpha, dtype=np.float64)
    out = np.zeros(arr.shape, dtype=np.float64)
    fin = np.isfinite(arr)
    if int(fin.sum()) < 2:
        return out
    vals = arr[fin]
    if float(np.ptp(vals)) <= 1e-15:
        return out
    mu1 = float(np.mean(vals))
    sd1 = float(np.std(vals, ddof=1))
    if not math.isfinite(sd1) or sd1 <= 1e-15:
        return out
    z = np.clip((vals - mu1) / sd1, -clip_sigma, clip_sigma)
    z = z - float(np.mean(z))
    sd2 = float(np.std(z, ddof=1))
    if math.isfinite(sd2) and sd2 > 1e-15:
        z = np.clip(z / sd2, -clip_sigma, clip_sigma)
    out[fin] = z
    return out


def _try_solve_problem(
    prob: cp.Problem,
    w_var: cp.Variable,
    target_w: float,
) -> tuple[NDArray[np.float64] | None, str, str]:
    """Solve CVXPY QP with ``CLARABEL`` (QDLDL) primary and ``OSQP`` fallback."""
    solver_attempts: tuple[tuple[str, Any, dict[str, Any]], ...] = (
        (
            "CLARABEL",
            cp.CLARABEL,
            {
                "direct_solve_method": "qdldl",
                "tol_gap_abs": 1e-7,
                "tol_gap_rel": 1e-7,
                "tol_feas": 1e-7,
                "max_iter": 200,
            },
        ),
        (
            "OSQP",
            cp.OSQP,
            {
                "eps_abs": 1e-6,
                "eps_rel": 1e-6,
                "max_iter": 10000,
                "polishing": True,
            },
        ),
    )
    last_status = "solver_error"
    last_solver = "NONE"
    for solver_name, solver_obj, kwargs in solver_attempts:
        last_solver = solver_name
        try:
            prob.solve(solver=solver_obj, **kwargs)
            last_status = str(prob.status)
            if prob.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE} and w_var.value is not None:
                w_val = np.asarray(w_var.value, dtype=np.float64).ravel()
                if (
                    bool(np.isfinite(w_val).all())
                    and abs(float(w_val.sum()) - target_w) <= 1e-3
                    and float(w_val.min()) >= -1e-3
                ):
                    return w_val, solver_name, last_status
        except Exception as exc:  # pragma: no cover - defensive solver guard
            last_status = f"exception:{type(exc).__name__}"
    return None, last_solver, last_status


def solve_single_date_qp(
    *,
    alpha_raw: NDArray[np.float64],
    w_b: NDArray[np.float64],
    w_prev: NDArray[np.float64],
    lw: LedoitWolfLowRank,
    X_styles: NDArray[np.float64],
    style_bands: NDArray[np.float64],
    is_constituent: NDArray[np.bool_],
    is_unbuyable: NDArray[np.bool_],
    is_unsellable: NDArray[np.bool_],
    active_cap: float,
    abs_cap: float,
    constituent_floor: float = 1.0,
    target_w: float = DEFAULT_TARGET_STOCK_WEIGHT,
    alpha_scale: float = DEFAULT_ALPHA_SCALE,
    gamma_risk: float = DEFAULT_GAMMA_RISK,
    lambda_turn: float = DEFAULT_LAMBDA_TURN,
    dust_threshold: float = 1e-6,
) -> SingleDateSolveResult:
    """Solve one rebalance date's benchmark-anchored convex QP with 5-tier relaxation ladder."""
    t0 = time.perf_counter()
    N = len(w_b)
    w_b_arr = np.asarray(w_b, dtype=np.float64)
    w_prev_arr = np.asarray(w_prev, dtype=np.float64)
    is_con = np.asarray(is_constituent, dtype=bool)
    unbuy = np.asarray(is_unbuyable, dtype=bool)
    unsell = np.asarray(is_unsellable, dtype=bool)
    X_arr = np.asarray(X_styles, dtype=np.float64)
    bands_arr = np.asarray(style_bands, dtype=np.float64)

    z_alpha = standardize_candidate_alpha(alpha_raw, clip_sigma=3.0)
    alpha_ann = float(alpha_scale) * z_alpha

    if constituent_floor >= 1.0 - 1e-12:
        lb_base = np.where(is_con, np.maximum(0.0, w_b_arr - active_cap), 0.0)
        ub_base = np.where(is_con, np.minimum(abs_cap, w_b_arr + active_cap), 0.0)
    else:
        lb_base = np.where(is_con, np.maximum(0.0, w_b_arr - active_cap), 0.0)
        ub_base = np.where(is_con, np.minimum(abs_cap, w_b_arr + active_cap), active_cap)

    # Strictly causal unbuyable lock: zero new buys.
    ub = np.where(unbuy, np.minimum(ub_base, w_prev_arr), ub_base)
    ub = np.maximum(ub, 0.0)
    lb_relaxed = np.minimum(lb_base, ub)

    # Strictly causal unsellable lock (Tier 0): cannot liquidate held limit-down/suspended stocks.
    unsell_held = unsell & (w_prev_arr > 0.0)
    ub_locked = np.where(unsell_held, np.maximum(ub, w_prev_arr), ub)
    lb_locked = np.where(unsell_held, np.maximum(lb_relaxed, w_prev_arr), lb_relaxed)

    con_floor_w_base = float(constituent_floor) * float(target_w)
    locked_non_con_w = float(w_prev_arr[unsell_held & (~is_con)].sum())
    con_floor_w_locked = min(con_floor_w_base, max(0.0, float(target_w) - locked_non_con_w))

    ann_sessions = float(ANNUALIZATION_SESSIONS)
    c_lr = ann_sessions * ((1.0 - lw.delta) / float(lw.T))
    c_dg = ann_sessions * (lw.delta * lw.mu)
    risk_half = 0.5 * float(gamma_risk)

    def _build_and_solve(
        *,
        lb_vec: NDArray[np.float64],
        ub_vec: NDArray[np.float64],
        con_floor_w_eff: float,
        style_mult: float | None,
        soft_slack: bool,
    ) -> tuple[NDArray[np.float64] | None, str, str]:
        if float(lb_vec.sum()) > target_w + 1e-6 or float(ub_vec.sum()) < target_w - 1e-6:
            return None, "PRECHECK", "box_infeasible"
        if float(ub_vec[is_con].sum()) < con_floor_w_eff - 1e-6:
            return None, "PRECHECK", "constituent_floor_infeasible"

        w = cp.Variable(N)
        y = cp.Variable(lw.T)
        d = w - w_b_arr
        active_var_ann = c_lr * cp.sum_squares(y) + c_dg * cp.sum_squares(d)
        obj_expr = (
            alpha_ann @ w
            - risk_half * active_var_ann
            - float(lambda_turn) * cp.norm1(w - w_prev_arr)
        )

        cons: list[Any] = [
            y == lw.R_centered @ d,
            w >= lb_vec,
            w <= ub_vec,
            cp.sum(w) == target_w,
        ]
        if constituent_floor < 1.0 - 1e-12:
            cons.append(cp.sum(w[is_con]) >= con_floor_w_eff)

        if X_arr.shape[0] > 0:
            if soft_slack:
                s_style = cp.Variable(X_arr.shape[0], nonneg=True)
                cons.append(X_arr @ d <= bands_arr + s_style)
                cons.append(X_arr @ d >= -bands_arr - s_style)
                obj_expr = obj_expr - 100.0 * cp.sum(s_style)
            elif style_mult is not None:
                b_eff = bands_arr * float(style_mult)
                cons.append(X_arr @ d <= b_eff)
                cons.append(X_arr @ d >= -b_eff)

        prob = cp.Problem(cp.Maximize(obj_expr), cons)
        return _try_solve_problem(prob, w, target_w)

    tier_plan: tuple[
        tuple[SolveTier, NDArray[np.float64], NDArray[np.float64], float, float | None, bool],
        ...,
    ] = (
        ("tier0_optimal", lb_locked, ub_locked, con_floor_w_locked, 1.0, False),
        ("tier1_relaxed_lock", lb_relaxed, ub, con_floor_w_base, 1.0, False),
        ("tier2_relaxed_style", lb_relaxed, ub, con_floor_w_base, 1.5, False),
        ("tier3_soft_style_slack", lb_relaxed, ub, con_floor_w_base, None, True),
    )

    chosen_w: NDArray[np.float64] | None = None
    chosen_tier: SolveTier = "tier4_hold_prev_or_bench"
    chosen_solver = "FALLBACK"
    chosen_status = "fallback_hold"

    for tier_name, lb_v, ub_v, cf_w, st_m, is_soft in tier_plan:
        w_sol, slv, st = _build_and_solve(
            lb_vec=lb_v,
            ub_vec=ub_v,
            con_floor_w_eff=cf_w,
            style_mult=st_m,
            soft_slack=is_soft,
        )
        if w_sol is not None:
            chosen_w = w_sol
            chosen_tier = tier_name
            chosen_solver = slv
            chosen_status = st
            break

    if chosen_w is None:
        if float(w_prev_arr.sum()) > 1e-8:
            chosen_w = np.maximum(w_prev_arr, 0.0)
        else:
            chosen_w = np.maximum(w_b_arr, 0.0)
        chosen_tier = "tier4_hold_prev_or_bench"
        chosen_solver = "FALLBACK_HOLD"
        chosen_status = "fallback_hold_prev_or_bench"

    w_clean = np.where(chosen_w >= dust_threshold, chosen_w, 0.0)
    w_sum = float(w_clean.sum())
    if w_sum <= 1e-12:
        w_clean = np.maximum(w_b_arr, 0.0)
        w_sum = float(w_clean.sum())
    w_clean = w_clean * (float(target_w) / w_sum)

    d_final = w_clean - w_b_arr
    pred_var_ann = evaluate_lw_active_var_ann(lw, d_final)
    pred_te_ann = math.sqrt(max(pred_var_ann, 0.0))
    planned_turn = 0.5 * float(np.sum(np.abs(w_clean - w_prev_arr)))
    max_style_unit = (
        float(np.max(np.abs((X_arr @ d_final) / float(target_w))))
        if X_arr.shape[0] > 0
        else 0.0
    )
    n_holdings = int((w_clean > 0.0).sum())
    con_share = float(w_clean[is_con].sum() / float(target_w))
    solve_ms = (time.perf_counter() - t0) * 1000.0

    return SingleDateSolveResult(
        weights=w_clean,
        tier=chosen_tier,
        solver_used=chosen_solver,
        cvxpy_status=chosen_status,
        solve_ms=solve_ms,
        lw_delta=lw.delta,
        lw_mu=lw.mu,
        predicted_te_ann=pred_te_ann,
        planned_one_way_turnover=planned_turn,
        max_active_style_unit=max_style_unit,
        n_holdings=n_holdings,
        constituent_weight_share=con_share,
    )
