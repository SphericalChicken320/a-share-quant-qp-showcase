"""Unit tests for Newey-West VIF, DSR, N*, BH-FDR, and Bonferroni audits."""
from __future__ import annotations

import numpy as np
import pytest

from quant_qp_showcase.stats_audit import (
    audit_return_stream,
    benjamini_hochberg_qvalues,
    bonferroni_pvalues,
    compute_dsr,
    compute_newey_west_vif,
    solve_breakeven_trials_n_star,
)


def test_newey_west_vif_detects_positive_autocorrelation() -> None:
    rng = np.random.default_rng(55)
    n = 1500
    white = rng.normal(0.0, 0.01, size=n)
    vif_white = compute_newey_west_vif(white, max_lag=5)
    assert 0.8 < vif_white < 1.25

    # Construct AR(1) series with rho = 0.5 -> theoretical VIF > 2.
    ar1 = np.zeros(n, dtype=np.float64)
    eps = rng.normal(0.0, 0.01, size=n)
    for t in range(1, n):
        ar1[t] = 0.5 * ar1[t - 1] + eps[t]
    vif_ar1 = compute_newey_west_vif(ar1, max_lag=5)
    assert vif_ar1 > 2.0


def test_dsr_monotone_in_n_and_breakeven_n_star_exact() -> None:
    sr_daily = 2.54 / np.sqrt(252.0)  # annualized IR = 2.54
    t_eff = 1400.0
    dsr_16, _ = compute_dsr(sr_daily, n_trials=16, t_eff=t_eff)
    dsr_250, _ = compute_dsr(sr_daily, n_trials=250, t_eff=t_eff)
    dsr_2013, _ = compute_dsr(sr_daily, n_trials=2013, t_eff=t_eff)

    assert dsr_16 > dsr_250 > dsr_2013 > 0.95

    n_star = solve_breakeven_trials_n_star(sr_daily, t_eff=t_eff, target_dsr=0.95)
    assert n_star > 2013.0
    dsr_at_n_star, _ = compute_dsr(sr_daily, n_trials=n_star, t_eff=t_eff)
    assert dsr_at_n_star == pytest.approx(0.95, abs=1e-4)


def test_bh_fdr_and_bonferroni_adjustments() -> None:
    pvals = [0.001, 0.04, 0.02, 0.50]
    qvals = benjamini_hochberg_qvalues(pvals)
    bonf = bonferroni_pvalues(pvals)

    assert qvals.shape == (4,)
    assert np.all((qvals >= np.asarray(pvals) - 1e-12) & (qvals <= 1.0))
    assert np.all(qvals <= bonf + 1e-12)
    assert qvals[0] == pytest.approx(0.004, abs=1e-12)
    assert bonf[0] == pytest.approx(0.004, abs=1e-12)
    assert bonf[3] == pytest.approx(1.0, abs=1e-12)


def test_audit_return_stream_end_to_end() -> None:
    rng = np.random.default_rng(77)
    r = rng.normal(0.0008, 0.005, size=1455)
    audit = audit_return_stream(r, trial_grid=(16, 60, 2013))
    payload = audit.to_dict()

    assert payload["sessions"] == 1455
    assert payload["sr_ann"] > 1.5
    assert payload["dsr_by_n"][16]["dsr_nw"] > payload["dsr_by_n"][2013]["dsr_nw"]
    assert payload["breakeven_n_star_dsr95_nw"] > 0.0
