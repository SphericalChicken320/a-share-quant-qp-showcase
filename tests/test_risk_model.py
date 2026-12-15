"""Unit tests for 8-dim Lite-Barra styles and exact O(T^2 N) Ledoit-Wolf shrinkage."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_qp_showcase.risk_model import (
    LITE_BARRA_STYLES,
    build_lite_barra_style_panels,
    compute_ledoit_wolf_low_rank,
    cross_sectional_mad_zscore,
    evaluate_lw_active_var_ann,
    materialize_dense_lw_cov,
)


def test_ledoit_wolf_low_rank_matches_dense_to_machine_precision() -> None:
    rng = np.random.default_rng(2026)
    T, N = 120, 200
    # Factor + idiosyncratic returns with some missing observations and one sparse stock.
    factors = rng.normal(0.0, 0.012, size=(T, 5))
    loadings = rng.normal(0.0, 0.8, size=(5, N))
    returns = factors @ loadings + rng.normal(0.0, 0.018, size=(T, N))
    returns[:10, 0] = np.nan        # still >= 20 valid obs
    returns[:110, 1] = np.nan       # < 20 valid obs -> shrunk purely to diagonal

    lw = compute_ledoit_wolf_low_rank(returns, min_periods=20)
    assert 0.0 <= lw.delta <= 1.0
    assert lw.mu > 0.0
    assert lw.n_valid_stocks == N - 1

    # Explicit dense Ledoit-Wolf shrinkage verification.
    Sigma_dense = materialize_dense_lw_cov(lw)
    assert Sigma_dense.shape == (N, N)
    assert np.allclose(Sigma_dense, Sigma_dense.T, atol=1e-14)

    for _ in range(10):
        d = rng.normal(0.0, 0.01, size=N)
        d -= np.mean(d)
        var_low_rank = evaluate_lw_active_var_ann(lw, d)
        var_dense = 252.0 * float(d @ Sigma_dense @ d)
        assert var_low_rank == pytest.approx(var_dense, abs=1e-10, rel=1e-10)


def test_cross_sectional_mad_zscore_winsorizes_outliers_and_standardizes() -> None:
    dates = pd.bdate_range("2024-01-02", periods=3)
    cols = [f"00000{i}.SZ" for i in range(1, 11)]
    raw = pd.DataFrame(np.tile(np.arange(1.0, 11.0), (3, 1)), index=dates, columns=cols)
    raw.iloc[0, -1] = 1e6  # extreme outlier
    pool = pd.DataFrame(True, index=dates, columns=cols, dtype=bool)
    pool.iloc[1, 0] = False  # out-of-pool stock should become NaN

    z = cross_sectional_mad_zscore(raw, pool, mad_sigma=3.0)
    assert np.isnan(z.iloc[1, 0])
    for i in range(3):
        row = z.iloc[i].dropna()
        assert float(row.mean()) == pytest.approx(0.0, abs=1e-12)
        assert float(row.std(ddof=1)) == pytest.approx(1.0, abs=1e-12)
    # Outlier winsorized so max Z-score remains bounded well below raw extreme.
    assert float(z.iloc[0].max()) < 3.0


def test_build_lite_barra_style_panels_all_8_styles_causal() -> None:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2023-06-01", periods=150)
    cols = [f"6000{i:02d}.SH" for i in range(40)]
    rets = rng.normal(0.0002, 0.02, size=(150, 40))
    close = pd.DataFrame(10.0 * np.cumprod(1.0 + rets, axis=0), index=dates, columns=cols)
    amount = pd.DataFrame(rng.uniform(1e7, 5e8, size=(150, 40)), index=dates, columns=cols)
    circ_mv = pd.DataFrame(rng.uniform(1e9, 5e10, size=(150, 40)), index=dates, columns=cols)
    pb = pd.DataFrame(rng.uniform(0.8, 6.0, size=(150, 40)), index=dates, columns=cols)
    dv = pd.DataFrame(rng.uniform(0.0, 0.04, size=(150, 40)), index=dates, columns=cols)
    pool = pd.DataFrame(True, index=dates, columns=cols, dtype=bool)

    panels = build_lite_barra_style_panels(close, amount, circ_mv, pb, dv, pool)
    assert tuple(panels.keys()) == LITE_BARRA_STYLES
    # After 120-day warmup, every style is populated and cross-sectionally standardized.
    last_dt = dates[-1]
    for name, df in panels.items():
        row = df.loc[last_dt].dropna()
        assert len(row) == 40, f"{name} missing values on last date"
        assert float(row.mean()) == pytest.approx(0.0, abs=1e-10)
        assert float(row.std(ddof=1)) == pytest.approx(1.0, abs=1e-10)
