"""Desensitized A-Share Quantitative Portfolio Construction & Audit Showcase.

Core production-grade infrastructure primitives extracted from a full-lifecycle
A-share index-enhancement & market-neutral research platform:

1. ``pit_guard``: Strict point-in-time (PIT) announcement-date alignment,
   holdout isolation guards, pure SH/SZ symbol hygiene, and PIT drifted
   benchmark Total Return (TR) reconstruction.
2. ``signal_eval``: Layer 2 signal research primitives — cross-sectional RankIC
   with Newey-West t-stat, multi-horizon IC decay & autocorrelation half-life,
   quantile monotonicity diagnostics, Purged + Embargo walk-forward splits, and
   analytical dual-track IR blending.
3. ``risk_model``: Strictly causal 8-dimensional Lite-Barra style panel builder
   (MAD-3sigma winsorization + Z-score) and exact O(T^2 N) low-rank + diagonal
   Ledoit-Wolf (2004) shrinkage covariance.
4. ``qp_optimizer``: Benchmark-anchored zero-tuning convex QP optimizer with
   8-dim style box constraints, causal limit/suspension locks, and a
   deterministic 5-tier feasibility relaxation ladder (CLARABEL / OSQP).
5. ``futures_hedge``: Dual-benchmark market-neutral index-futures hedge
   accounting with margin dilution K = 1 + h*m, discount stress grids,
   residual OLS Beta, and exact breakeven discount solvers.
6. ``stats_audit``: Newey-West lag-L VIF autocorrelation-adjusted Sharpe/IR,
   Probabilistic & Deflated Sharpe Ratios (PSR/DSR), breakeven trial capacity
   N*, Benjamini-Hochberg FDR, and Bonferroni corrections.
"""
from __future__ import annotations

from .futures_hedge import (
    DEFAULT_DISCOUNT_GRID,
    DEFAULT_HEDGE_RATIO,
    DEFAULT_MARGIN_RATE,
    compute_breakeven_discounts,
    compute_nav_and_drawdown,
    compute_neutral_daily_returns,
    compute_ols_beta_and_corr,
    compute_return_metrics,
    evaluate_futures_hedge_grid,
    evaluate_stress_windows,
)
from .pit_guard import (
    PitAlignmentResult,
    PitBenchmarkResult,
    align_pit_financial_panel,
    build_pit_benchmark_weights_and_tr,
    enforce_dev_date_cutoff,
    is_shsz_code,
)
from .qp_optimizer import (
    BENCHMARK_STOCK_BOUNDS,
    DEFAULT_ALPHA_SCALE,
    DEFAULT_GAMMA_RISK,
    DEFAULT_LAMBDA_TURN,
    DEFAULT_STYLE_BANDS_UNIT,
    DEFAULT_TARGET_STOCK_WEIGHT,
    BenchmarkQpSpec,
    SingleDateSolveResult,
    SolveTier,
    solve_single_date_qp,
    standardize_candidate_alpha,
)
from .risk_model import (
    LITE_BARRA_STYLES,
    LedoitWolfLowRank,
    build_lite_barra_style_panels,
    compute_ledoit_wolf_low_rank,
    cross_sectional_mad_zscore,
    evaluate_lw_active_var_ann,
    materialize_dense_lw_cov,
)
from .signal_eval import (
    QuantileProfile,
    RankIcAudit,
    WalkForwardSplit,
    compute_daily_rank_ic,
    compute_forward_returns,
    compute_ic_decay_and_autocorr,
    compute_quantile_monotonicity,
    generate_purged_walk_forward_splits,
    theoretical_blend_ir,
)
from .stats_audit import (
    MultipleTestingAudit,
    audit_return_stream,
    benjamini_hochberg_qvalues,
    bonferroni_pvalues,
    compute_dsr,
    compute_newey_west_vif,
    solve_breakeven_trials_n_star,
)

__all__ = [
    "BENCHMARK_STOCK_BOUNDS",
    "DEFAULT_ALPHA_SCALE",
    "DEFAULT_DISCOUNT_GRID",
    "DEFAULT_GAMMA_RISK",
    "DEFAULT_HEDGE_RATIO",
    "DEFAULT_LAMBDA_TURN",
    "DEFAULT_MARGIN_RATE",
    "DEFAULT_STYLE_BANDS_UNIT",
    "DEFAULT_TARGET_STOCK_WEIGHT",
    "LITE_BARRA_STYLES",
    "BenchmarkQpSpec",
    "LedoitWolfLowRank",
    "MultipleTestingAudit",
    "PitAlignmentResult",
    "PitBenchmarkResult",
    "QuantileProfile",
    "RankIcAudit",
    "SingleDateSolveResult",
    "SolveTier",
    "WalkForwardSplit",
    "align_pit_financial_panel",
    "audit_return_stream",
    "benjamini_hochberg_qvalues",
    "bonferroni_pvalues",
    "build_lite_barra_style_panels",
    "build_pit_benchmark_weights_and_tr",
    "compute_breakeven_discounts",
    "compute_daily_rank_ic",
    "compute_dsr",
    "compute_forward_returns",
    "compute_ic_decay_and_autocorr",
    "compute_ledoit_wolf_low_rank",
    "compute_nav_and_drawdown",
    "compute_neutral_daily_returns",
    "compute_newey_west_vif",
    "compute_ols_beta_and_corr",
    "compute_quantile_monotonicity",
    "compute_return_metrics",
    "cross_sectional_mad_zscore",
    "enforce_dev_date_cutoff",
    "evaluate_futures_hedge_grid",
    "evaluate_lw_active_var_ann",
    "evaluate_stress_windows",
    "generate_purged_walk_forward_splits",
    "is_shsz_code",
    "materialize_dense_lw_cov",
    "solve_breakeven_trials_n_star",
    "solve_single_date_qp",
    "standardize_candidate_alpha",
    "theoretical_blend_ir",
]
