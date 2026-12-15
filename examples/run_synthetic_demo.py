"""Self-contained synthetic-data end-to-end showcase demo (zero external data required).

Demonstrates all six core infrastructure modules on a synthetic 320-session,
120-stock A-share-style SH/SZ universe in under 2 seconds:
1. Strict PIT financial disclosure alignment (zero lookahead) & PIT Benchmark TR reconstruction.
2. Layer 2 signal screening: RankIC / NW-t, IC decay, autocorrelation half-life,
   quantile monotonicity & Purged Walk-Forward splits.
3. Strictly causal 8-dim Lite-Barra style matrix & exact O(T^2 N) Ledoit-Wolf shrinkage.
4. Weekly Naive Top-10% EW vs. Benchmark-Anchored Convex QP index enhancement.
5. Dual-benchmark market-neutral futures hedge accounting (h=0.95, m=0.15, K=1.1425).
6. Newey-West VIF + PSR/DSR/N* + BH-FDR multiple-testing statistical audit.

Run:
    python examples/run_synthetic_demo.py
    python examples/run_synthetic_demo.py --save-plot docs/figures/synthetic_qp_showcase.png
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

# Allow running directly without editable install.
_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from quant_qp_showcase import (  # noqa: E402
    DEFAULT_DISCOUNT_GRID,
    DEFAULT_STYLE_BANDS_UNIT,
    DEFAULT_TARGET_STOCK_WEIGHT,
    LITE_BARRA_STYLES,
    align_pit_financial_panel,
    audit_return_stream,
    benjamini_hochberg_qvalues,
    build_lite_barra_style_panels,
    build_pit_benchmark_weights_and_tr,
    compute_daily_rank_ic,
    compute_forward_returns,
    compute_ic_decay_and_autocorr,
    compute_ledoit_wolf_low_rank,
    compute_neutral_daily_returns,
    compute_quantile_monotonicity,
    compute_return_metrics,
    evaluate_futures_hedge_grid,
    generate_purged_walk_forward_splits,
    solve_single_date_qp,
    theoretical_blend_ir,
)


def _generate_synthetic_market(
    n_sessions: int = 320,
    n_stocks: int = 120,
    seed: int = 42,
) -> dict[str, object]:
    """Generate a realistic synthetic SH/SZ equity market with factor structure & dividends."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-07-03", periods=n_sessions)
    symbols = [
        f"{600000 + i:06d}.SH" if i < n_stocks // 2 else f"{1 + i:06d}.SZ"
        for i in range(n_stocks)
    ]

    # Latent stock attributes (size, beta, idiosyncratic vol).
    log_cap_base = rng.normal(loc=22.5, scale=0.85, size=n_stocks)
    true_beta = np.clip(rng.normal(loc=1.0, scale=0.25, size=n_stocks), 0.4, 1.8)
    size_loading = (log_cap_base - np.mean(log_cap_base)) / np.std(log_cap_base)
    value_loading = rng.normal(0.0, 1.0, size=n_stocks)
    idio_vol = rng.uniform(0.012, 0.028, size=n_stocks)

    # Daily factor realizations: market, size, value, and a weak synthetic alpha factor.
    f_mkt = rng.normal(0.00025, 0.0125, size=n_sessions)
    f_size = rng.normal(-0.00010, 0.0065, size=n_sessions)
    f_val = rng.normal(0.00008, 0.0050, size=n_sessions)

    # Synthetic research alpha signal (contaminated with a small-cap tilt to illustrate
    # why Naive Top-10% incurs huge tracking error while QP neutralizes style drift).
    true_alpha_signal = np.zeros((n_sessions, n_stocks), dtype=np.float64)
    stock_ret_ex_div = np.zeros((n_sessions, n_stocks), dtype=np.float64)
    div_yield_daily = np.zeros((n_sessions, n_stocks), dtype=np.float64)

    for t in range(n_sessions):
        if t == 0:
            s_t = rng.normal(0.0, 1.0, size=n_stocks)
        else:
            # Persistent cross-sectional alpha signal (autocorr ~0.85) + intentional size bias.
            s_t = 0.85 * true_alpha_signal[t - 1] + math.sqrt(1.0 - 0.85**2) * rng.normal(
                0.0, 1.0, size=n_stocks
            )
        true_alpha_signal[t] = s_t

        # Next-day alpha payoff uses t-1 signal (strictly causal) + market/style/idio shocks.
        alpha_payoff = 0.00085 * true_alpha_signal[t - 1] if t > 0 else 0.0
        eps = rng.normal(0.0, 1.0, size=n_stocks) * idio_vol
        r_t = (
            true_beta * f_mkt[t]
            + 0.35 * size_loading * f_size[t]
            + 0.25 * value_loading * f_val[t]
            + alpha_payoff
            + eps
        )
        stock_ret_ex_div[t] = np.clip(r_t, -0.098, 0.098)

        # Annual ex-dividend event (~1.6% annual dividend yield on half of stocks).
        if t % 250 == 180:
            payers = rng.random(n_stocks) < 0.6
            div_yield_daily[t, payers] = rng.uniform(0.012, 0.030, size=int(payers.sum()))

    # Post-adjusted close embeds dividends; raw close drops on ex-dividend date.
    stock_ret_tr = stock_ret_ex_div + div_yield_daily
    post_adj_close = pd.DataFrame(
        10.0 * np.cumprod(1.0 + stock_ret_tr, axis=0),
        index=dates,
        columns=symbols,
    )
    raw_close = pd.DataFrame(
        10.0 * np.cumprod(1.0 + stock_ret_ex_div, axis=0),
        index=dates,
        columns=symbols,
    )

    circ_mv = pd.DataFrame(
        np.exp(log_cap_base)[None, :] * (raw_close.to_numpy() / 10.0),
        index=dates,
        columns=symbols,
    )
    amount = pd.DataFrame(
        circ_mv.to_numpy() * rng.uniform(0.008, 0.035, size=(n_sessions, n_stocks)),
        index=dates,
        columns=symbols,
    )
    pb = pd.DataFrame(
        np.clip(np.exp(0.7 - 0.35 * value_loading)[None, :] * (raw_close.to_numpy() / 10.0), 0.4, 15.0),
        index=dates,
        columns=symbols,
    )
    dv_ratio = pd.DataFrame(
        np.tile(rng.uniform(0.0, 0.035, size=n_stocks), (n_sessions, 1)),
        index=dates,
        columns=symbols,
    )
    pool_mask = pd.DataFrame(True, index=dates, columns=symbols, dtype=bool)

    # Observed research signal includes an intentional -0.65 * size tilt (mimicking A-share
    # small-cap reversal signals) to demonstrate QP style neutralization in action.
    alpha_score = pd.DataFrame(
        true_alpha_signal - 0.65 * size_loading[None, :],
        index=dates,
        columns=symbols,
    )

    # Periodic benchmark constituent snapshots (every 60 sessions).
    snap_rows: list[dict[str, object]] = []
    for snap_idx in range(0, n_sessions, 60):
        s_dt = dates[snap_idx]
        mv_row = circ_mv.iloc[snap_idx].to_numpy(dtype=np.float64)
        w = mv_row / float(mv_row.sum())
        for sym, wt in zip(symbols, w, strict=True):
            snap_rows.append({"snapshot_date": s_dt, "ts_code": sym, "weight": float(wt)})
    snapshots_df = pd.DataFrame(snap_rows)

    # Construct matching spot Price Index (ex-dividend drifted) for dual-benchmark demo.
    w_px = circ_mv.iloc[0].to_numpy(dtype=np.float64)
    w_px = w_px / float(w_px.sum())
    px_level = np.ones(n_sessions, dtype=np.float64) * 5000.0
    for t in range(1, n_sessions):
        if t % 60 == 1:
            mv_prev = circ_mv.iloc[t - 1].to_numpy(dtype=np.float64)
            w_px = mv_prev / float(mv_prev.sum())
        r_px = float(np.dot(w_px, stock_ret_ex_div[t]))
        px_level[t] = px_level[t - 1] * (1.0 + r_px)
        w_px = w_px * (1.0 + stock_ret_ex_div[t])
        w_px /= float(w_px.sum())
    price_index_close = pd.Series(px_level, index=dates, name="price_index_close")

    # Synthetic quarterly financial disclosures for PIT alignment audit.
    disc_rows: list[dict[str, object]] = []
    for sym_i, sym in enumerate(symbols[:20]):
        for q_end, ann_dt, roe in [
            ("2023-06-30", "2023-08-25", 0.08 + 0.002 * sym_i),
            ("2023-09-30", "2023-10-28", 0.09 + 0.002 * sym_i),
            ("2023-12-31", "2024-04-20", 0.11 + 0.002 * sym_i),
            ("2024-06-30", "2024-08-26", 0.10 + 0.002 * sym_i),
        ]:
            disc_rows.append(
                {"ts_code": sym, "end_date": q_end, "ann_date": ann_dt, "roe": roe}
            )
    disclosures_df = pd.DataFrame(disc_rows)

    return {
        "dates": dates,
        "symbols": symbols,
        "post_adj_close": post_adj_close,
        "raw_close": raw_close,
        "circ_mv": circ_mv,
        "amount": amount,
        "pb": pb,
        "dv_ratio": dv_ratio,
        "pool_mask": pool_mask,
        "alpha_score": alpha_score,
        "snapshots_df": snapshots_df,
        "price_index_close": price_index_close,
        "disclosures_df": disclosures_df,
        "stock_ret_tr": pd.DataFrame(stock_ret_tr, index=dates, columns=symbols),
    }


def _save_showcase_figure(
    output_path: Path,
    *,
    eval_dates: pd.DatetimeIndex,
    ex_naive: np.ndarray,
    ex_qp: np.ndarray,
    m_naive: dict[str, float],
    m_qp: dict[str, float],
    style_names: list[str],
    naive_style_abs_max: np.ndarray,
    qp_style_abs_max: np.ndarray,
    qp_daily_ret: np.ndarray,
    naive_daily_ret: np.ndarray,
    pr_eval: np.ndarray,
    tr_eval: np.ndarray,
    be_discounts: dict[str, float],
) -> None:
    """Render a clean 3-panel publication-grade figure from synthetic demo results."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.7,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.55), dpi=220)
    fig.patch.set_facecolor("white")

    c_qp = "#1D4ED8"     # Deep institutional blue
    c_naive = "#94A3B8"  # Muted slate gray
    c_accent = "#DC2626" # Crimson threshold
    c_amber = "#D97706"  # Amber secondary box

    # --- Panel A: Cumulative Active Excess NAV ---
    ax0 = axes[0]
    nav_naive = (np.cumprod(1.0 + ex_naive) - 1.0) * 100.0
    nav_qp = (np.cumprod(1.0 + ex_qp) - 1.0) * 100.0
    ax0.axhline(0.0, color="#64748B", linewidth=0.9, linestyle="--", alpha=0.8)
    ax0.plot(
        eval_dates,
        nav_naive,
        color=c_naive,
        linewidth=1.6,
        linestyle="--",
        label=f"Naive Top-10% EW (IR {m_naive['sharpe']:.2f}, TE {m_naive['annual_volatility']:.1%})",
    )
    ax0.plot(
        eval_dates,
        nav_qp,
        color=c_qp,
        linewidth=2.2,
        label=f"Benchmark QP (IR {m_qp['sharpe']:.2f}, TE {m_qp['annual_volatility']:.1%})",
    )
    ax0.fill_between(eval_dates, 0.0, nav_qp, where=nav_qp >= 0.0, color=c_qp, alpha=0.08)
    ax0.set_title("A. Cumulative Excess Return vs. PIT TR")
    ax0.set_ylabel("Cumulative Active Return (%)")
    ax0.grid(True, linestyle=":", alpha=0.9)
    ax0.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax0.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax0.tick_params(axis="x", rotation=22)
    ax0.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.3)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    # --- Panel B: Max |Active Style Exposure| Across 8 Lite-Barra Styles ---
    ax1 = axes[1]
    y_pos = np.arange(len(style_names))
    bar_h = 0.36
    ax1.barh(
        y_pos + bar_h / 2,
        naive_style_abs_max,
        height=bar_h,
        color=c_naive,
        alpha=0.85,
        label="Naive Top-10% EW",
    )
    ax1.barh(
        y_pos - bar_h / 2,
        qp_style_abs_max,
        height=bar_h,
        color=c_qp,
        alpha=0.92,
        label="Benchmark QP",
    )
    ax1.axvline(0.25, color=c_accent, linewidth=1.2, linestyle="--", label="Core Bound (±0.25σ)")
    ax1.axvline(0.35, color=c_amber, linewidth=1.1, linestyle=":", label="Sec. Bound (±0.35σ)")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(style_names)
    ax1.invert_yaxis()
    ax1.set_xlabel("Max |Active Style Exposure| (σ)")
    ax1.set_title("B. 8-Dim Lite-Barra Style Neutralization")
    ax1.grid(True, axis="x", linestyle=":", alpha=0.9)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # --- Panel C: Smooth Futures Hedge Discount Stress Curve (QP vs Naive) ---
    ax2 = axes[2]
    d_grid = np.linspace(0.0, 0.10, 41)
    qp_ann_rets: list[float] = []
    naive_ann_rets: list[float] = []
    for d in d_grid:
        r_n_qp = compute_neutral_daily_returns(qp_daily_ret, pr_eval, discount_ann=float(d))
        r_n_nv = compute_neutral_daily_returns(naive_daily_ret, pr_eval, discount_ann=float(d))
        qp_ann_rets.append(compute_return_metrics(r_n_qp, idx_ret=pr_eval)["annual_return"] * 100.0)
        naive_ann_rets.append(compute_return_metrics(r_n_nv, idx_ret=pr_eval)["annual_return"] * 100.0)

    d_pct = d_grid * 100.0
    ax2.axhline(0.0, color="#64748B", linewidth=0.9, linestyle="--", alpha=0.8)
    ax2.plot(
        d_pct,
        naive_ann_rets,
        color=c_naive,
        linewidth=1.7,
        linestyle="--",
        label="Naive Top-10% EW Hedged",
    )
    ax2.plot(
        d_pct,
        qp_ann_rets,
        color=c_qp,
        linewidth=2.3,
        label="Benchmark QP Hedged",
    )
    ax2.fill_between(
        d_pct,
        0.0,
        qp_ann_rets,
        where=np.array(qp_ann_rets) >= 0.0,
        color=c_qp,
        alpha=0.08,
    )

    # Mark 4% baseline stress discount and exact BE_0 breakeven point.
    r4_qp = compute_return_metrics(
        compute_neutral_daily_returns(qp_daily_ret, pr_eval, discount_ann=0.04),
        idx_ret=pr_eval,
    )
    ax2.scatter([4.0], [r4_qp["annual_return"] * 100.0], color=c_qp, s=36, zorder=5)
    ax2.annotate(
        f"4% disc: {r4_qp['annual_return']:+.2%}\n(Sh {r4_qp['sharpe']:.2f}, MDD {r4_qp['max_drawdown']:.1%})",
        xy=(4.0, r4_qp["annual_return"] * 100.0),
        xytext=(0.55, -2.55),
        color="#1E3A8A",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#EFF6FF", "edgecolor": "#BFDBFE"},
        arrowprops={"arrowstyle": "->", "color": c_qp, "lw": 1.0},
    )

    be0 = be_discounts["discount_for_ann_return_0pct"] * 100.0
    if 0.0 <= be0 <= 10.0:
        ax2.axvline(be0, color=c_accent, linewidth=1.3, linestyle="--")
        ax2.scatter([be0], [0.0], color=c_accent, s=34, zorder=5)
        ax2.annotate(
            f"QP BE_0 = {be0:.2f}%",
            xy=(be0, 0.0),
            xytext=(min(be0 + 0.45, 6.7), 2.15),
            color=c_accent,
            fontsize=8.5,
            fontweight="bold",
            arrowprops={"arrowstyle": "->", "color": c_accent, "lw": 1.0},
        )

    ax2.set_xlabel("Annualized Futures Discount (%)")
    ax2.set_ylabel("Net Hedged Ann. Return (%)")
    ax2.set_title("C. Futures Hedge Discount Stress (K=1.1425)")
    ax2.grid(True, linestyle=":", alpha=0.9)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.2)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "A-Share Multi-Factor & Convex QP Research Showcase — Synthetic End-to-End Demo (Zero External Data)",
        fontsize=11.5,
        fontweight="bold",
        y=0.975,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run synthetic end-to-end quant QP showcase demo.")
    parser.add_argument(
        "--save-plot",
        type=Path,
        default=None,
        help="Optional output PNG path for the 3-panel showcase chart (requires matplotlib).",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    print("=" * 78)
    print("A-Share Multi-Factor & Convex QP Research Showcase — Synthetic End-to-End Demo")
    print("=" * 78)

    mkt = _generate_synthetic_market(n_sessions=320, n_stocks=120, seed=42)
    dates: pd.DatetimeIndex = mkt["dates"]  # type: ignore[assignment]
    symbols: list[str] = mkt["symbols"]  # type: ignore[assignment]
    post_adj_close: pd.DataFrame = mkt["post_adj_close"]  # type: ignore[assignment]
    circ_mv: pd.DataFrame = mkt["circ_mv"]  # type: ignore[assignment]
    amount: pd.DataFrame = mkt["amount"]  # type: ignore[assignment]
    pb: pd.DataFrame = mkt["pb"]  # type: ignore[assignment]
    dv_ratio: pd.DataFrame = mkt["dv_ratio"]  # type: ignore[assignment]
    pool_mask: pd.DataFrame = mkt["pool_mask"]  # type: ignore[assignment]
    alpha_score: pd.DataFrame = mkt["alpha_score"]  # type: ignore[assignment]
    snapshots_df: pd.DataFrame = mkt["snapshots_df"]  # type: ignore[assignment]
    price_index_close: pd.Series = mkt["price_index_close"]  # type: ignore[assignment]
    disclosures_df: pd.DataFrame = mkt["disclosures_df"]  # type: ignore[assignment]
    stock_ret_tr: pd.DataFrame = mkt["stock_ret_tr"]  # type: ignore[assignment]

    # 1. Strict PIT Alignment & Benchmark TR Reconstruction
    pit_roe = align_pit_financial_panel(
        disclosures_df,
        dates,
        symbols[:20],
        value_col="roe",
        max_dev_date="2024-12-31",
    )
    bench = build_pit_benchmark_weights_and_tr(
        "000852.SH",
        snapshots_df,
        price_index_close,
        post_adj_close,
        dates,
        max_dev_date="2024-12-31",
    )
    print("\n[1] Layer 1 — PIT Hygiene & Benchmark TR Reconstruction")
    print(f"    PIT Financial max_lookahead_days : {pit_roe.pit_max_lookahead_days} (strictly 0)")
    print(f"    PIT Benchmark max_lookahead_days : {bench.audit['pit_max_lookahead_days']} (strictly 0)")
    print(f"    TR vs Price Index daily corr     : {bench.audit['pearson_corr_tr_vs_price']:.6f}")
    print(
        f"    Ann. TR vs Price Return          : "
        f"{bench.audit['tr_annualized_return']:+.2%} vs {bench.audit['price_annualized_return']:+.2%} "
        f"(div spread {bench.audit['annualized_dividend_spread']:+.2%})"
    )

    # 2. Layer 2 — Signal Evaluation, Decay, Monotonicity & Purged Walk-Forward Splits
    fwd5 = compute_forward_returns(post_adj_close, horizon=5)
    ic5 = compute_daily_rank_ic(alpha_score, fwd5, horizon=5)
    decay = compute_ic_decay_and_autocorr(
        alpha_score, post_adj_close, horizons=(1, 5, 10), autocorr_lags=(1, 5, 10)
    )
    q_prof = compute_quantile_monotonicity(alpha_score, fwd5, n_quantiles=5)
    wf_splits = generate_purged_walk_forward_splits(
        dates, train_sessions=160, val_sessions=40, purge_gap_sessions=5, embargo_sessions=5
    )
    blend_ir_demo = theoretical_blend_ir(1.79, 1.80, corr=0.10)
    print("\n[2] Layer 2 — Signal Screening & Purged Walk-Forward Diagnostics")
    print(
        f"    5-Day RankIC / NW-t / Positive%  : "
        f"{ic5.mean_ic:+.4f} / {ic5.nw_t_stat:+.2f} / {ic5.positive_ratio:.1%}"
    )
    print(
        f"    5-Quantile Monotonicity / Spread : "
        f"{q_prof.spearman_monotonicity:+.2f} / {q_prof.top_bottom_spread:+.3%} "
        f"(autocorr half-life {decay['autocorr_half_life_sessions']:.1f}d)"
    )
    print(
        f"    Purged WF Splits (5d gap)        : {len(wf_splits)} folds | "
        f"Analytical Linear+ML Blend IR (rho=0.10): {blend_ir_demo:.2f}"
    )

    # 3. Strictly Causal 8-Dim Lite-Barra Style Panels
    style_panels = build_lite_barra_style_panels(
        post_adj_close, amount, circ_mv, pb, dv_ratio, pool_mask
    )
    style_names = list(LITE_BARRA_STYLES)
    print(f"\n[3] Layer 3a — 8-Dim Lite-Barra Risk Model Built: {', '.join(style_names)}")

    # 4. Backtest Window after 125-day warmup (for 120d Beta/Mom/LW covariance)
    warmup = 125
    live_dates = dates[warmup:]
    n_live = len(live_dates)
    n_stocks = len(symbols)
    target_w = DEFAULT_TARGET_STOCK_WEIGHT
    style_bands_vec = np.array([DEFAULT_STYLE_BANDS_UNIT[s] * target_w for s in style_names])

    w_prev_qp = np.zeros(n_stocks, dtype=np.float64)
    w_prev_naive = np.zeros(n_stocks, dtype=np.float64)
    qp_daily_ret = np.zeros(n_live - 1, dtype=np.float64)
    naive_daily_ret = np.zeros(n_live - 1, dtype=np.float64)
    qp_turns: list[float] = []
    naive_turns: list[float] = []
    tier0_count = 0
    total_rebal = 0
    max_style_observed = 0.0
    qp_style_abs_max = np.zeros(len(style_names), dtype=np.float64)
    naive_style_abs_max = np.zeros(len(style_names), dtype=np.float64)

    # Fee model: 0.15% round-trip friction proxy (applied to one-way turnover).
    one_way_cost = 0.0015

    w_cur_qp = np.zeros(n_stocks, dtype=np.float64)
    w_cur_naive = np.zeros(n_stocks, dtype=np.float64)
    rng_lock = np.random.default_rng(123)

    for idx in range(n_live - 1):
        sig_dt = live_dates[idx]
        exec_dt = live_dates[idx + 1]
        global_sig_i = warmup + idx

        if idx % 5 == 0:
            total_rebal += 1
            w_b_unit = bench.weights_eod.loc[sig_dt, symbols].to_numpy(dtype=np.float64)
            w_b_scaled = w_b_unit * target_w
            alpha_vec = alpha_score.loc[sig_dt, symbols].to_numpy(dtype=np.float64)

            # 120-session strictly trailing return matrix for exact O(T^2 N) Ledoit-Wolf.
            ret_win = stock_ret_tr.iloc[global_sig_i - 120 : global_sig_i].to_numpy(dtype=np.float64)
            lw = compute_ledoit_wolf_low_rank(ret_win, min_periods=20)

            X_mat = np.vstack(
                [
                    np.nan_to_num(
                        style_panels[s].loc[sig_dt, symbols].to_numpy(dtype=np.float64), nan=0.0
                    )
                    for s in style_names
                ]
            )

            # Simulate occasional causal limit-up / limit-down locks (~2% of names).
            is_unbuy = rng_lock.random(n_stocks) < 0.02
            is_unsell = rng_lock.random(n_stocks) < 0.02

            res = solve_single_date_qp(
                alpha_raw=alpha_vec,
                w_b=w_b_scaled,
                w_prev=w_prev_qp,
                lw=lw,
                X_styles=X_mat,
                style_bands=style_bands_vec,
                is_constituent=np.ones(n_stocks, dtype=bool),
                is_unbuyable=is_unbuy,
                is_unsellable=is_unsell,
                active_cap=0.025,
                abs_cap=0.045,
                constituent_floor=1.0,
                target_w=target_w,
            )
            if res.tier == "tier0_optimal":
                tier0_count += 1
            max_style_observed = max(max_style_observed, res.max_active_style_unit)
            qp_style_exp = np.abs(X_mat @ (res.weights - w_b_scaled)) / target_w
            qp_style_abs_max = np.maximum(qp_style_abs_max, qp_style_exp)

            t_qp = 0.5 * float(np.sum(np.abs(res.weights - w_cur_qp)))
            qp_turns.append(t_qp)
            w_cur_qp = res.weights.copy()
            w_prev_qp = res.weights.copy()

            # Naive Top-10% Equal-Weight baseline (95% invested).
            top_k = max(1, int(math.ceil(0.10 * n_stocks)))
            top_idx = np.argsort(alpha_vec)[-top_k:]
            w_new_naive = np.zeros(n_stocks, dtype=np.float64)
            w_new_naive[top_idx] = target_w / float(top_k)
            naive_style_exp = np.abs(X_mat @ (w_new_naive - w_b_scaled)) / target_w
            naive_style_abs_max = np.maximum(naive_style_abs_max, naive_style_exp)

            t_naive = 0.5 * float(np.sum(np.abs(w_new_naive - w_cur_naive)))
            naive_turns.append(t_naive)
            w_cur_naive = w_new_naive
            w_prev_naive = w_new_naive
            fee_qp = t_qp * one_way_cost
            fee_naive = t_naive * one_way_cost
        else:
            fee_qp = 0.0
            fee_naive = 0.0

        r_exec = stock_ret_tr.loc[exec_dt, symbols].to_numpy(dtype=np.float64)
        qp_daily_ret[idx] = float(np.dot(w_cur_qp, r_exec)) - fee_qp
        naive_daily_ret[idx] = float(np.dot(w_cur_naive, r_exec)) - fee_naive

        # Drift weights end-of-day.
        w_cur_qp = w_cur_qp * (1.0 + r_exec) / (1.0 + qp_daily_ret[idx])
        w_cur_naive = w_cur_naive * (1.0 + r_exec) / (1.0 + naive_daily_ret[idx])
        w_prev_qp = w_cur_qp
        w_prev_naive = w_cur_naive

    eval_dates = live_dates[1:]
    tr_eval = bench.daily_returns.loc[eval_dates, "tr_close_ret"].to_numpy(dtype=np.float64)
    pr_eval = bench.daily_returns.loc[eval_dates, "price_idx_ret"].to_numpy(dtype=np.float64)

    ex_qp = (1.0 + qp_daily_ret) / (1.0 + tr_eval) - 1.0
    ex_naive = (1.0 + naive_daily_ret) / (1.0 + tr_eval) - 1.0
    m_qp = compute_return_metrics(ex_qp, idx_ret=tr_eval)
    m_naive = compute_return_metrics(ex_naive, idx_ret=tr_eval)

    print("\n[4] Layer 3b — Index Enhancement Comparison (Weekly Rebalance, 1x Cost vs. PIT TR)")
    print(
        f"    QP Exact Optimal Rate (Tier-0)   : {tier0_count}/{total_rebal} "
        f"({100.0 * tier0_count / max(total_rebal, 1):.1f}%), max |style| = {max_style_observed:.3f} sigma"
    )
    print(
        f"    {'Portfolio':<18} {'Ann Excess':>11} {'IR':>7} {'TE':>8} {'ExMDD':>8} "
        f"{'Avg 1-Way Turn':>15}"
    )
    print(
        f"    {'Naive Top-10% EW':<18} {m_naive['annual_return']:>+10.2%} {m_naive['sharpe']:>7.2f} "
        f"{m_naive['annual_volatility']:>7.2%} {m_naive['max_drawdown']:>7.2%} "
        f"{np.mean(naive_turns):>14.2%}"
    )
    print(
        f"    {'Benchmark QP':<18} {m_qp['annual_return']:>+10.2%} {m_qp['sharpe']:>7.2f} "
        f"{m_qp['annual_volatility']:>7.2%} {m_qp['max_drawdown']:>7.2%} "
        f"{np.mean(qp_turns):>14.2%}"
    )

    # 5. Dual-Benchmark Market-Neutral Futures Hedge (h=0.95, m=0.15, K=1.1425)
    hedge = evaluate_futures_hedge_grid(
        eval_dates,
        qp_daily_ret,
        pr_eval,
        tr_ret=tr_eval,
        discount_grid=DEFAULT_DISCOUNT_GRID,
    )
    be = hedge["breakeven_discounts"]
    h4 = hedge["by_discount"]["4pct"]
    print("\n[5] Layer 4a — Dual-Benchmark Market-Neutral Futures Hedge (h=0.95, m=0.15, K=1.1425)")
    print(
        f"    4% Ann. Discount Net Return / Sharpe / MaxDD : "
        f"{h4['annual_return']:+.2%} / {h4['sharpe']:.2f} / {h4['max_drawdown']:.2%} "
        f"(Residual Beta = {h4['residual_beta_vs_index']:+.4f})"
    )
    print(
        f"    Breakeven Discount (Zero-Ret BE_0 / Sh=1.0)  : "
        f"{be['discount_for_ann_return_0pct']:+.2%} / {be['discount_for_sharpe_1p0']:+.2%}"
    )

    # 6. Newey-West VIF + PSR/DSR + BH-FDR Statistical Audit
    audit_naive = audit_return_stream(ex_naive, trial_grid=(16, 60, 250))
    audit_qp = audit_return_stream(ex_qp, trial_grid=(16, 60, 250))
    bh_q = benjamini_hochberg_qvalues([audit_naive.p_one_sided_nw, audit_qp.p_one_sided_nw])
    print("\n[6] Layer 4b — Newey-West VIF & Deflated Sharpe Ratio (DSR) Audit")
    print(
        f"    Naive Top-10% : IR={audit_naive.sr_ann:.2f}, NW-VIF={audit_naive.nw_vif:.3f}, "
        f"DSR(N=60)={audit_naive.dsr_by_n[60]['dsr_nw']:.4f}, BH-q={bh_q[0]:.4g}"
    )
    print(
        f"    Benchmark QP  : IR={audit_qp.sr_ann:.2f}, NW-VIF={audit_qp.nw_vif:.3f}, "
        f"DSR(N=60)={audit_qp.dsr_by_n[60]['dsr_nw']:.4f}, N*={audit_qp.breakeven_n_star_dsr95_nw:.1f}, "
        f"BH-q={bh_q[1]:.4g}"
    )

    if args.save_plot is not None:
        _save_showcase_figure(
            args.save_plot,
            eval_dates=eval_dates,
            ex_naive=ex_naive,
            ex_qp=ex_qp,
            m_naive=m_naive,
            m_qp=m_qp,
            style_names=style_names,
            naive_style_abs_max=naive_style_abs_max,
            qp_style_abs_max=qp_style_abs_max,
            qp_daily_ret=qp_daily_ret,
            naive_daily_ret=naive_daily_ret,
            pr_eval=pr_eval,
            tr_eval=tr_eval,
            be_discounts=be,
        )
        print(f"\nSaved showcase figure -> {args.save_plot}")

    print(f"\nCompleted cleanly in {time.perf_counter() - t_start:.2f}s.")


if __name__ == "__main__":
    main()
