# A-Share Quant Portfolio Construction, Risk & Audit Infrastructure Showcase

[![CI](https://github.com/SphericalChicken320/a-share-quant-qp-showcase/actions/workflows/ci.yml/badge.svg)](https://github.com/SphericalChicken320/a-share-quant-qp-showcase/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)

[English](README.md) | [简体中文](README_CN.md)

A desensitized, self-contained Python showcase of the core portfolio construction, point-in-time (PIT) data hygiene, signal evaluation, risk modeling, convex quadratic programming (QP), market-neutral index-futures hedging, and multiple-testing audit infrastructure extracted from a full-lifecycle A-share daily-frequency quantitative research platform.

> **Open-Source vs. Proprietary Boundary**
> - **Included in this repository**: Production-grade infrastructure primitives covering all 4 architectural layers (`pit_guard`, `signal_eval`, `risk_model`, `qp_optimizer`, `futures_hedge`, `stats_audit`), a self-contained synthetic-data end-to-end demo (<2s, zero external data), and a full `pytest` verification suite with GitHub Actions CI.
> - **Intentionally withheld (private)**: Proprietary alpha factor formulas & sleeve weights, 92-feature ML specification & trained LightGBM binaries, vendor API keys, and raw market databases.

![Synthetic End-to-End Showcase: Naive Top-10% EW vs. Benchmark-Anchored Convex QP](docs/figures/synthetic_qp_showcase.png)
*Figure: Self-contained synthetic SH/SZ market demo generated directly by `examples/run_synthetic_demo.py` (zero external data). Left: cumulative active return vs. PIT Total Return benchmark. Center: 8-dim Lite-Barra style exposure strictly bounded inside `±0.25σ / ±0.35σ` boxes vs. Naive `2.0σ` drift. Right: market-neutral futures hedge sensitivity across annualized discounts (`0%–10%`) with exact breakeven `BE_0`.*

---

## 1. End-to-End System Architecture

```mermaid
flowchart TD
    L1["Layer 1: PIT Data Hygiene & Benchmark TR\n(ann_date <= trade_date, pure SH/SZ, zero non-PIT industry,\nconstituent-drifted Total Return reconstruction)"]
    L2["Layer 2: Signal Screening & Purged Walk-Forward\n(RankIC / NW-t, IC Decay & Half-Life, Quantile Monotonicity,\nPurged + Embargo WF Splits; proprietary alpha recipes withheld)"]
    L3["Layer 3: Benchmark-Anchored Zero-Tuning Convex QP\n(Exact O(T^2 N) 120d Ledoit-Wolf + 8-Dim Lite-Barra Style Boxes\n+ Causal Limit/Suspension Locks + 5-Tier Relaxation Ladder)"]
    L4["Layer 4: Dual-Benchmark Futures Hedge & Statistical Audit\n(TR Active vs Price-Index Short IM/IC, Margin K = 1.1425,\nNW-VIF DSR / BH-FDR over N = 2,013 Trials, One-Shot OOS)"]

    L1 --> L2
    L1 --> L3
    L2 --> L3
    L3 --> L4
```

### Core Engineering Highlights

1. **Zero-Lookahead PIT & Total Return Benchmark (`pit_guard.py`)**:
   - Aligns irregular financial disclosures strictly via `ann_date <= trade_date` (handling restatements without backward leakage) and audits `pit_max_lookahead_days == 0`.
   - Reconstructs dividend-inclusive Total Return (`TR`) benchmarks from periodic constituent snapshots (`snapshot_date < trade_date`) and post-adjusted closes, cross-checked against official spot price indices (empirical daily correlation `0.9996+`).
   - Enforces pure Shanghai/Shenzhen (`.SH/.SZ`) symbol hygiene (excluding Beijing Stock Exchange `.BJ`) and a Burn-and-Advance holdout boundary guard.
2. **Signal Screening, Decay & Purged Walk-Forward Validation (`signal_eval.py`)**:
   - Computes daily cross-sectional Spearman `RankIC`, Newey-West autocorrelation-adjusted $t$-statistics for overlapping multi-day horizons, multi-horizon IC decay, signal rank autocorrelation half-life, and quantile monotonicity profiles (separating monotonic linear factors from non-monotonic/tail-hook features suited for tree models).
   - Generates strictly causal **Purged + Embargo Walk-Forward** train/validation splits enforcing `train_end + purge_gap < val_start`, plus closed-form analytical dual-track IR diversification blending.
3. **8-Dim Lite-Barra Style Model & Exact $O(T^2 N)$ Ledoit-Wolf Shrinkage (`risk_model.py`)**:
   - Constructs 8 strictly causal, cross-sectionally `MAD-3σ` winsorized and Z-scored style factors (`Size_Large`, `Liq_High`, `Value_BP`, `DivYield`, `Mom120`, `Rev20`, `Vol60`, `Beta120`) without relying on non-PIT industry classification tables.
   - Computes exact Ledoit-Wolf (2004) shrinkage via the $T \times T$ Gram matrix $G = R R^\top$ in $O(T^2 N)$ time—matching dense $N \times N$ covariance to `< 1e-10` while keeping QP solves fast for $N = 1,000+$ constituents.
4. **Benchmark-Anchored Zero-Tuning Convex QP (`qp_optimizer.py`)**:
   - Solves the pre-registered objective (zero grid search on risk/turnover weights):
     $$\max_{w}\; \alpha_{\text{ann}}^\top w - \frac{\gamma}{2} \cdot 252 \cdot (w - w_b)^\top \hat{\Sigma}_{\text{LW}} (w - w_b) - \lambda_{\text{turn}} \|w - w_{\text{prev}}\|_1$$
   - Enforces `95%` equity budget, single-stock active/absolute caps, `±0.25σ` core / `±0.35σ` secondary 8-dim style boxes, constituent floors (`100%` or `≥80%`), strictly causal limit-up/down & suspension locks, and a deterministic 5-tier feasibility relaxation ladder (`CLARABEL` primary, `OSQP` fallback).
5. **Dual-Benchmark Market-Neutral Futures Hedge (`futures_hedge.py`)**:
   - Separates long active evaluation (vs. Total Return `TR`) from short index-futures settlement (vs. Price Index, avoiding double-counting dividends already priced into futures basis) for CSI 1000 (`IM`) and CSI 500 (`IC`) index futures:
     $$r_{\text{neutral}}(t) = \frac{r_{\text{long}}(t) - h \cdot r_{\text{idx,price}}(t) - h \cdot d_{\text{ann}} / 252}{1 + m \cdot h}$$
   - Incorporates futures margin capital dilution ($K = 1 + 0.15 \times 0.95 = 1.1425$), stress-tests `0%/4%/6%/8%` annualized futures discounts, and solves exact breakeven discounts for `Ann. Return = 0%` (`BE_0`) and `Sharpe = 1.0`.
6. **Anti-Overfitting Statistical Audit (`stats_audit.py`)**:
   - Computes Newey-West lag-5 Bartlett Variance Inflation Factor (`NW-VIF`) and effective sample size ($T_{\text{eff}} = T / \text{VIF}$), Lo/Mertens skewness-kurtosis Sharpe standard error, Probabilistic Sharpe Ratio (`PSR`), Bailey & López de Prado (2014) Deflated Sharpe Ratio (`DSR`), exact breakeven trial capacity $N^*$ at `DSR = 0.95`, Benjamini-Hochberg FDR $q$-values (`BH-q`), and Bonferroni adjustments.

---

## 2. Empirical Research Summary (Full Private Platform Receipts)

All figures below come from frozen Qlib event-driven backtests (`T+1` open matching, 100-share lot rounding, zero leverage, A-share stamp duty + commission + slippage, zero `.BJ`, zero non-PIT industry inputs). `1x Cost` denotes baseline transaction fees; `2x Stress Cost` doubles all transaction costs.

### 2.1 Development Period (`2019–2024`, `T = 1,455` Sessions) & Pre-Freeze DSR Audit (`N = 2,013` Trials)

| Benchmark & Portfolio (100% Constituents, vs. TR) | 1x Cost Ann. Excess | 1x Cost IR | 1x Cost TE | 1x Cost ExMDD | 2x Stress Cost (Excess / IR) | 2-Way Turnover | Pos. Years | IM/IC 4% Hedge (Ann / Sh / MDD / ResBeta) | Pre-Freeze DSR (`N=2,013`) | Breakeven $N^*$ |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| CSI 1000 — Naive Top-10% EW (Unified) | +16.43% | 1.38 | 10.30% | 13.54% | — | 21.1x/yr | 6/6 | — | 0.2881 | 5.6 |
| CSI 1000 — QP Linear Track | +9.18% | 1.79 | — | — | — | — | 6/6 | — | 0.7193 | 65.2 |
| CSI 1000 — QP ML Track | — | — | — | — | — | — | 6/6 | — | 0.7342 | 75.2 |
| **CSI 1000 — QP Unified (50/50)** | **+13.57%** | **2.54** | **4.58%** | **5.27%** | **+12.53% / 2.35** | **8.70x/yr** | **6/6** | **+8.56% / 2.21 / 3.96% / -0.019** (`BE_0 = 13.88%`) | **0.9916** (`BH-q = 5.17e-8`) | **41,488** |
| CSI 500 — QP Unified (50/50) | +7.94% | 1.45 | — | — | — | — | 6/6 | Sensitive to IC discount | 0.4328 (caution) | 11.2 |

- **Long-Horizon Linear Stability (`2015–2024`, 10y)**: CSI 1000 QP Linear Track achieved `+8.68%` ann. excess, `IR = 1.84`, `10/10` positive calendar years, and residual Beta `+0.001`.
- **5-Variant / 60-Backtest Ablation (Verdict: Baseline Retained)**:
  - Removing the low-turnover fundamental defensive sleeve degraded CSI 1000 Linear excess from `+9.18% -> +7.10%` and IM 4% hedged Sharpe from `1.36 -> 0.86`.
  - Pre-QP 8-dim OLS orthogonalization triggered a double-neutralization trap (higher paper ICIR, worse live net return: Unified excess `+14.24% -> +12.67%` under identical controls), confirming that QP soft/box risk control dominates hard pre-orthogonalization.

### 2.2 One-Shot Authorized Blind OOS Holdout (`2025-01-02 .. 2026-09-30`, `424` Sessions, Zero Post-Hoc Tuning)

Under a strict **Burn-and-Advance** protocol, the V1.0 production system was frozen (`SHA-256` manifest + `2024-12` 92/92 feature parity & `Spearman = 0.999998` cold-load gates) before opening `2025–2026.09` once. Across all 6 QP portfolios × 85 weekly rebalances, the optimizer achieved **`510 / 510` (100.0%) Exact Optimal solves (Tier-0, zero constraint relaxations, zero fallbacks)**.

| Benchmark & Portfolio (`2025.01–2026.09`, 1x Cost vs. TR) | Ann. Excess (vs. TR) | vs. 95% TR (IR) | IR (vs. TR) | TE | ExMDD | 2x Stress Cost (Excess / IR) | `2025` / `2026YTD` Excess | IM/IC 4% Hedge (Ann / Sh / MDD) | ResBeta |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| CSI 1000 — Naive Top-10% EW (Unified) | +6.95% | +7.69% | 0.23 | 17.70% | 26.33% | +4.40% / 0.12 | +3.39% / +7.28% | +1.78% / 0.19 / 24.61% | -0.404 |
| **CSI 1000 — QP Linear Track** | **+7.55%** | **+8.30% (1.45)** | **1.12** | **5.12%** | **4.57%** | **+5.68% / 0.82** | +0.75% / +10.25% | **+4.25% / 1.05 / 4.35%** (`BE_0 = 9.01%`) | **-0.048** |
| CSI 1000 — QP ML Track (21m static model) | +1.35% | +2.09% (0.33) | 0.13 | 5.31% | 11.60% | +0.40% / -0.02 | +5.19% / -1.87% | -0.26% / -0.04 / 10.12% | -0.041 |
| **CSI 1000 — QP Unified (50/50)** | **+3.57%** | **+4.31% (0.75)** | **0.49** | **5.11%** | **8.20%** | **+2.14% / 0.26** | **+2.35% / +3.28%** | **+1.35% / 0.35 / 6.92%** | **-0.044** |
| CSI 500 — Naive Top-10% EW (Unified) | -7.16% | -6.25% | -0.43 | 18.09% | 32.33% | -9.64% / -0.55 | -14.36% / +0.77% | -9.38% / -0.58 / 31.71% | -0.452 |
| **CSI 500 — QP Unified (50/50)** | **+2.19%** | **+3.10% (0.44)** | **0.23** | **5.95%** | **11.07%** | **+1.13% / 0.09** | -3.65% / +5.88% | -0.82% / -0.14 / 11.58% | **-0.050** |

**Key OOS & `2026Q2` Stress-Regime Findings (Diagnostic Attribution Only — Zero Retroactive Changes to V1.0)**:
- **Risk Control Held Under Extreme Stress**: During the `2026Q2` style/momentum squeeze (CSI 1000 cap-weighted `+15.62%` vs. constituent median `-13.14%`; `Vol60 +47.08%`, `Liq20 +44.60%`, `Mom120 +19.36%`), Naive portfolios suffered `-24.2% .. -30.3%` quarterly excess drawdowns, while convex QP cut CSI 1000 Unified TE by **`-71.1%`** (`17.70% -> 5.11%`), ExMDD by **`-68.9%`** (`26.33% -> 8.20%`), and residual Beta from `-0.404` to **`-0.044`**.
- **Calendar-Year Track Complementarity**: ML led in Year 1 after training (`2025: +5.19%` vs. Linear `+0.75%`), whereas Linear led in Year 2 (`2026YTD: +10.25%` vs. ML `-1.87%`), keeping Unified positive in both years (`+2.35%` and `+3.28%`).
- **Actionable Next-Version Engineering Diagnosis** (to be validated strictly on `2026-10-01+`): Raw ML 5-day RankIC remained alive (`+0.0811`, `NW-t = 5.04`), but live ML excess was dragged by (a) 21-month static single-fold staleness vs. 12-month rolling retrains in Dev, (b) slow `EMA10` lag (`autocorr = 0.9978`) with `-0.37σ` `Mom120` boundary exposure during `2026Q2`, and (c) `-75/-91 bp/yr` mechanical 5% cash drag in a `+29%..+32%` bull market.

> **Notation & Abbreviations**: `TR` = Total Return benchmark (dividend-inclusive); `IR` = Information Ratio; `TE` = Annualized Tracking Error; `ExMDD` = Excess Maximum Drawdown; `ResBeta` = OLS Residual Beta vs. index; `IM` / `IC` = CSI 1000 / CSI 500 index futures; `BE_0` = Breakeven annualized futures discount at 0% net return; `DSR` = Deflated Sharpe Ratio; `BH-q` = Benjamini-Hochberg FDR $q$-value; `NW-VIF` = Newey-West lag-5 Variance Inflation Factor; `EW` = Equal-Weight; `—` = Not tabulated in the primary freeze summary (only audited metrics are shown).

---

## 3. Repository Structure

```text
a-share-quant-qp-showcase/
├── .github/workflows/ci.yml              # Automated pytest + synthetic demo CI
├── README.md                             # English documentation (this file)
├── README_CN.md                          # 简体中文完整说明文档
├── docs/figures/synthetic_qp_showcase.png# 3-panel synthetic demo figure
├── src/quant_qp_showcase/
│   ├── pit_guard.py                      # Layer 1: Strict PIT alignment & TR benchmark reconstruction
│   ├── signal_eval.py                    # Layer 2: RankIC/NW-t, IC decay, monotonicity & Purged WF splits
│   ├── risk_model.py                     # Layer 3a: 8-dim Lite-Barra & exact O(T^2 N) Ledoit-Wolf shrinkage
│   ├── qp_optimizer.py                   # Layer 3b: Benchmark-anchored zero-tuning QP + 5-tier relaxation
│   ├── futures_hedge.py                  # Layer 4a: Dual-benchmark futures hedge & BE_0 solvers
│   └── stats_audit.py                    # Layer 4b: Newey-West VIF, PSR/DSR, N*, BH-FDR & Bonferroni
├── examples/
│   └── run_synthetic_demo.py             # Self-contained end-to-end demo (<2s, optional --save-plot)
├── tests/                                # Comprehensive pytest suite (22 tests across all 6 modules)
├── pyproject.toml
└── LICENSE
```

---

## 4. Quickstart

```bash
# 1. Install in editable mode (requires Python >= 3.10)
pip install -e ".[dev]"

# 2. Run the full unit test suite (including exact O(T^2 N) vs dense Ledoit-Wolf equivalence)
pytest -v

# 3. Run the self-contained synthetic end-to-end demo (zero external data required)
python examples/run_synthetic_demo.py

# 4. (Optional) Regenerate the 3-panel showcase chart (requires matplotlib: pip install -e ".[plot]")
python examples/run_synthetic_demo.py --save-plot docs/figures/synthetic_qp_showcase.png
```

---

## 5. License

MIT License — see [LICENSE](LICENSE).
