# A-Share Multi-Factor Alpha, Convex Portfolio Construction & Anti-Overfitting Research

[![CI](https://github.com/SphericalChicken320/a-share-quant-qp-showcase/actions/workflows/ci.yml/badge.svg)](https://github.com/SphericalChicken320/a-share-quant-qp-showcase/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)

[English](README.md) | [简体中文](README_CN.md)

This repository documents an empirical study of daily A-share index-enhancement and market-neutral equity strategies on CSI 1000 and CSI 500 (`2015–2026.09`). Alongside the audited backtest findings, it open-sources clean Python implementations of the six core research modules: point-in-time (PIT) data alignment, signal diagnostics, risk modeling, convex quadratic programming (QP) portfolio construction, index-futures hedging, and multiple-testing statistical audits.

![CSI 1000 Multi-Factor Alpha & Convex QP Empirical Summary (2019.01–2026.09)](docs/figures/empirical_csi1000_research_summary.png)
*Figure: Audited Qlib event-driven backtest results on CSI 1000 (`000852.SH`, 1x realistic transaction costs vs. PIT Total Return benchmark). Left: cumulative excess return across the `2019–2024` in-sample evaluation period (IS) and the zero-tuning `2025.01–2026.09` held-out OOS period (separated by the red V1.0 Freeze line, with the `2026Q2` style-reversal stress regime shaded). Center: excess drawdown containment—convex QP cuts OOS max excess drawdown by `68.9%` (`-26.3%` to `-8.2%`). Right: IM index-futures market-neutral net return across `0%–14%` annualized futures discounts (capital divisor `K = 1.1425`, reflecting 15% futures margin on 95% hedged equity) with exact breakeven discounts (`BE_0`).*

---

## 1. Research Questions & Core Empirical Findings

This study investigates four practical questions in A-share cross-sectional equity research:

1. **Multi-horizon linear & nonlinear signal complementarity**: A 13-factor linear model combining low-turnover fundamentals with short-horizon price-volume signals has only `0.442` cross-sectional correlation with a 92-feature purged walk-forward LightGBM model. Blending their scores 50/50 into a single QP portfolio lifts CSI 1000 `2019–2024` IS excess IR from `1.69` (Linear) and `1.93` (ML) to **`2.54`**, while netting opposing trades lowers two-way annual turnover to `8.70x` (vs. `21.11x` for naive Top-10% equal-weight).
2. **Pre-optimization style orthogonalization vs. QP risk control**: In a 5-variant, 60-backtest controlled ablation, OLS-orthogonalizing alpha signals against the 8 Barra-style factors *before* QP raises signal-level ICIR but *reduces* net portfolio excess return (`+14.24%` to `+12.67%` on the shared ablation baseline, `-157 bps/yr`). Pre-orthogonalization strips out valid alpha collinear with style factors before the optimizer can trade it off against risk. Keeping raw alpha scores intact and enforcing explicit Barra-style constraints (`±0.25σ / ±0.35σ`) inside the convex QP with Ledoit-Wolf shrinkage covariance consistently outperforms hard pre-orthogonalization.
3. **Multiple-testing discipline across the full research history**: Accounting for all `N = 2,013` historical experiments conducted in the private research library using Newey-West autocorrelation-adjusted Deflated Sharpe Ratio (`DSR`) and Benjamini-Hochberg FDR (`BH-q`), **only the 50/50 Blended QP on CSI 1000 clears `DSR > 0.95`** (`DSR = 0.9916`, `BH-q = 5.17e-8`, max independent trials `N* = 41,488`), whereas naive Top-10% (`DSR = 0.2881`), single-model QP (`0.7193 / 0.7342`), and CSI 500 (`0.4328`) do not.
4. **Strict IS/OOS split, one-shot OOS validation (`2025.01–2026.09`) & stress-regime attribution**: After freezing V1.0 parameters and model artifacts at the `2024-12-31` cutoff (zero post-hoc tuning), the portfolios faced a sharp `2026Q2` style and momentum reversal (CSI 1000 cap-weighted `+15.62%` vs. constituent median `-13.14%`; quarterly top-minus-bottom quintile spreads: `Vol60 +47.08%`, `Liq_High +44.60%`, `Mom120 +19.36%`). While naive portfolios suffered `-24.2%` to `-30.3%` quarterly excess drawdowns, convex QP cut CSI 1000 tracking error by **`71.1%`** (`17.70%` to `5.11%`), excess max drawdown by **`68.9%`** (`26.33%` to `8.20%`), and residual Beta from `-0.404` to **`-0.044`**. Linear QP delivered **`+7.55%` ann. excess (`IR 1.12`, IM hedged Sharpe `1.05` at 4% ann. discount)**, and the 50/50 Blended QP stayed positive in both calendar years (`+2.35%` in 2025, `+3.28%` in 2026YTD).

### 1.1 In-Sample Evaluation Period (IS, `2019–2024`, `1,455` Sessions) & Pre-Freeze Multiple-Testing Audit (`N = 2,013`)

All backtests use event-driven `T+1` open execution, 100-share lot rounding, zero leverage, realistic A-share stamp duty, commission, and slippage (`1x Cost`; `2x Stress` doubles all fees), pure Shanghai/Shenzhen constituents (`.SH/.SZ`), and exclude static (non-PIT) industry classifications. Every excess metric below is evaluated consistently against the historical-constituent PIT Total Return (`TR`) benchmark.

| Universe & Portfolio (100% Constituents, vs. PIT TR) | 1x Ann. Excess | 1x IR | TE | Excess MDD | 2x Cost Stress (Excess / IR) | 2-Way Turn. | Pos. Yrs | IM/IC Hedge @ 4% Disc. (Ann / Sh / MDD / ResBeta) | `BE_0` | DSR (`N=2,013`) | Max Trials `N*` |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| CSI 1000 — Naive Top-10% EW (Blended) | +15.51% | 1.24 | 10.30% | 13.54% | +12.90% / 1.02 | 21.11x/yr | 6/6 | +9.27% / 1.09 / 12.23% / -0.153 | 14.67% | 0.2881 | 5.6 |
| CSI 1000 — Linear Multi-Factor QP | +9.02% | 1.69 | 4.60% | 4.81% | +7.25% / 1.35 | 14.90x/yr | 6/6 | +4.94% / 1.31 / 3.41% / -0.022 | 9.80% | 0.7193 | 65.2 |
| CSI 1000 — Walk-Forward LightGBM QP | +12.36% | 1.93 | 5.46% | 9.45% | +11.55% / 1.81 | 6.66x/yr | 6/6 | +7.50% / 1.64 / 8.04% / -0.037 | 12.69% | 0.7342 | 75.2 |
| **CSI 1000 — Blended 50/50 QP** | **+13.57%** | **2.54** | **4.58%** | **5.27%** | **+12.53% / 2.35** | **8.70x/yr** | **6/6** | **+8.56% / 2.21 / 3.96% / -0.019** | **13.88%** | **0.9916** | **41,488** |
| CSI 500 — Blended 50/50 QP | +7.94% | 1.45 | 4.69% | 7.33% | +6.95% / 1.26 | 8.52x/yr | 6/6 | +4.65% / 1.20 / 6.37% / -0.034 | 9.47% | 0.4328 | 11.2 |

- **10-Year Linear Stability (`2015–2024`)**: CSI 1000 Linear Multi-Factor QP achieved `+8.68%` ann. excess, `IR = 1.84`, `10/10` positive calendar years, and residual Beta `+0.001`.
- **Fundamental Factor Ablation (`2019–2024`)**: On a controlled ablation baseline prior to the final V1.0 freeze, removing the low-turnover fundamental signal group cut CSI 1000 linear excess from `+9.18%` to `+7.10%` (`-208 bps/yr`) and IM hedged Sharpe (at 4% ann. discount) from `1.36` to `0.86`.

### 1.2 Held-Out Out-of-Sample Validation (OOS, `2025-01-02` to `2026-09-30`, `424` Sessions, Zero Post-Hoc Tuning)

Following a strict **Burn-and-Advance** OOS protocol (freeze once, evaluate once, and test future changes only on subsequent unseen data), V1.0 parameters and model artifacts were locked via checksum after confirming cross-sectional signal reproduction on `2024-12` across all 92 features (`Spearman = 0.999998`). Across all 6 OOS QP portfolios (Linear, LightGBM, and Blended on both CSI 1000 and CSI 500; 85 weekly rebalances each), the convex solver achieved `510 / 510` (100.0%) exact optimal solutions with zero constraint relaxation (key portfolios summarized below).

| Universe & Portfolio (`2025.01–2026.09`, 1x Cost vs. PIT TR) | Ann. Excess (vs. TR) | vs. 95% TR (IR) | IR (vs. TR) | TE | Excess MDD | 2x Cost Stress (Excess / IR) | `2025` / `2026YTD` Excess | IM/IC Hedge @ 4% Disc. (Ann / Sh / MDD) | ResBeta |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| CSI 1000 — Naive Top-10% EW (Blended) | +6.95% | +7.69% (0.30) | 0.23 | 17.70% | 26.33% | +4.40% / 0.12 | +3.39% / +7.28% | +1.78% / 0.19 / 24.61% | -0.404 |
| **CSI 1000 — Linear Multi-Factor QP** | **+7.55%** | **+8.30% (1.45)** | **1.12** | **5.12%** | **4.57%** | **+5.68% / 0.82** | +0.75% / +10.25% | **+4.25% / 1.05 / 4.35%** (`BE_0 = 9.01%`) | **-0.048** |
| CSI 1000 — LightGBM QP (21m static model) | +1.35% | +2.09% (0.33) | 0.13 | 5.31% | 11.60% | +0.40% / -0.02 | +5.19% / -1.87% | -0.26% / -0.04 / 10.12% | -0.041 |
| **CSI 1000 — Blended 50/50 QP** | **+3.57%** | **+4.31% (0.75)** | **0.49** | **5.11%** | **8.20%** | **+2.14% / 0.26** | **+2.35% / +3.28%** | **+1.35% / 0.35 / 6.92%** (`BE_0 = 5.62%`) | **-0.044** |
| CSI 500 — Naive Top-10% EW (Blended) | -7.16% | -6.25% (-0.39) | -0.43 | 18.09% | 32.33% | -9.64% / -0.55 | -14.36% / +0.77% | -9.38% / -0.58 / 31.71% | -0.452 |
| **CSI 500 — Blended 50/50 QP** | **+2.19%** | **+3.10% (0.44)** | **0.23** | **5.95%** | **11.07%** | **+1.13% / 0.09** | -3.65% / +5.88% | -0.82% / -0.14 / 11.58% | **-0.050** |

**OOS Diagnostic Attribution (Post-Hoc Analysis Only—V1.0 Unchanged)**:
- **Calendar-year complementarity held out-of-sample**: LightGBM led in Year 1 after training (`2025: +5.19%` vs. Linear `+0.75%`), while Linear led in Year 2 (`2026YTD: +10.25%` vs. LightGBM `-1.87%`), keeping the 50/50 blend positive in both years.
- **Why LightGBM's portfolio excess lagged despite an intact 5-day RankIC (`+0.0811`, `NW-t = 5.04`)**:
  1. *Model staleness*: the OOS evaluation ran one static fold for 21 months vs. 12-month rolling retrains in IS;
  2. *Signal smoothing lag*: slow 10-day EMA smoothing (daily autocorrelation `0.9978`) kept `Mom120` pinned against its `-0.35σ` QP bound (averaging `-0.37σ` after inter-rebalance drift) during the `2026Q2` momentum reversal;
  3. *Cash drag*: holding a 5% cash reserve cost `75–91 bps/yr` mechanically during the strong OOS rally (CSI 1000 TR `+30.4%` and CSI 500 TR `+35.4%` cumulative; evaluated against `95% TR`, IR rises to `1.45` for Linear and `0.75` for Blended).
- **Post-V1 extensions & next-version boundaries**: Real IM/IC contract roll-curve hedging, PyTorch neural-network ablation, and AUM capacity / market-impact optimization have since been audited in **Section 1.3** below (strictly preserving the `2024-12-31` IS cutoff and never modifying the frozen V1.0 OOS record); any production promotion remains gated on fresh unseen data from Oct 2026 onward.

> **Glossary**: `TR` = Total Return benchmark (dividends reinvested); `IR` = Information Ratio; `TE` = Annualized Tracking Error; `Excess MDD` = Excess Maximum Drawdown; `ResBeta` = OLS Residual Beta vs. index; `IM` / `IC` = CSI 1000 / CSI 500 index futures; `BE_0` = Annualized futures discount where net hedged return equals `0%`; `DSR` = Deflated Sharpe Ratio (Bailey & López de Prado, 2014); `N*` = Maximum independent trials sustainable at `DSR = 0.95`.

### 1.3 Post-V1 Research Extensions (Strict IS `≤ 2024-12-31` & Post-V1 Diagnostic)

All model-selection extensions below were conducted strictly on `≤ 2024-12-31` (`0` post-2024 rows; `88 / 88` frozen V1.0 artifact checksums verified unchanged), keeping the one-shot V1.0 OOS benchmark intact. Together they test three institutional questions: **deep-learning complementarity**, **real futures roll-curve basis risk**, and **large-AUM market-impact capacity**.

1. **PyTorch Neural Network Comparison & Disciplined Exclusion (`2019–2024` IS, 8 Controlled Variants)**:
   - Evaluated 8 walk-forward PyTorch architectures (`ResMLP`, `GatedMLP`, cross-sectional IC loss, and FiLM macro-regime conditioning) on the exact same daily tabular feature set as LightGBM (`91–92` features, 21-day purge).
   - **Macro FiLM conditioning was falsified**: none of the FiLM variants outperformed the plain no-macro `ResMLP`.
   - **High collinearity with GBDT led to exclusion**: the 3-seed bagged `ResMLP` delivered solid standalone signal (`CSI 1000 6y EMA10 RankIC = 0.1188`, `6/6` positive years vs. LightGBM `0.1246`), but exhibited **`0.895` cross-sectional correlation with LightGBM** on CSI 1000 (`0.903` full market, `0.866` CSI 500)—far higher than Linear vs. LightGBM (`0.442`). Adding the NN into a three-model blended QP gave mixed 2x-cost results (`+0.068` IR on CSI 1000 from `2.27` to `2.34`, but `-0.187` IR on CSI 500 from `1.18` to `0.99`), failing pre-specified inclusion criteria and resulting in an explicit decision to omit it from the production blend.
2. **Real CFFEX `IM` / `IC` Futures Roll-Curve Hedging Audit (Close MTM, `T-2` Roll, `0.23 bp` Comm. + `2 bp` One-Way Slippage)**:
   - Replaced static `4%` discount assumptions with actual CFFEX `IM` and `IC` daily contract prices across front-month (`~12.4` rolls/yr) and quarterly (`~4.2` rolls/yr) roll schedules:

| Window & Contract (`T-2` Front-Month Roll, 1x Equity Cost, V1.0 Blended QP) | Static 4% Hedge (Ann / Sharpe / Vol) | Real CFFEX Hedge (Ann / Sharpe / Vol / MDD) | Realized Eff. Discount (Ref. Disc.) | Realized Basis Drag / Roll Execution Cost |
|---|---:|---:|---:|---:|
| IS Post-IM Listing (`2022.07–2024.12`) — CSI 1000 / `IM` | +5.59% / 1.63 / 3.36% | **+1.38% / 0.26 / 5.94% / 8.68%** | **8.74%** (equiv. static `8.89%`) | Deepening basis + vol expansion |
| IS 6-Year (`2019–2024`) — CSI 500 / `IC` | +4.71% / 1.22 / 3.85% | **+0.92% / 0.19 / 5.72% / 11.63%** | **8.32%** (equiv. static `8.43%`) | Deepening basis + vol expansion |
| Post-V1 Diagnostic (`2025.01–2026.09`) — CSI 1000 / `IM` (Blended) | +1.35% / 0.35 / — | **-5.81% / -1.05 / 5.55% / 13.63%** | **12.81%** (quoted `14.26%`) | `12.17%/yr` / `0.46%/yr` |
| Post-V1 Diagnostic (`2025.01–2026.09`) — CSI 1000 / `IM` (Linear) | +4.25% / 1.05 / — | **-3.12% / -0.54 / 5.61% / 10.72%** | **12.82%** (quoted `14.26%`) | `12.17%/yr` / `0.46%/yr` |
| Post-V1 Diagnostic (`2025.01–2026.09`) — CSI 500 / `IC` (Blended) | -0.82% / -0.14 / — | **-6.31% / -1.10 / 5.79% / 16.40%** | **10.85%** (quoted `12.16%`) | `10.24%/yr` / `0.46%/yr` |

   - **Takeaway**: Static `4%` stress tests understate both the *level* (`8.3%–12.8%` effective drag) and the *daily basis volatility* (expanding hedged volatility from `3.36%` to `5.94%` in IS) of A-share small/mid-cap index futures; explicit roll-curve and basis-regime modeling is essential whenever stock alpha (`+7.5%` to `+13.6%`) sits near prevailing futures discounts.
3. **Market-Impact & AUM Capacity Frontier (`2019–2024` IS, 160-Cell Grid Across `¥100M–¥5B` AUM)**:
   - Evaluated ex-post square-root market impact ($Y = 0.5$ baseline; cross-checked over 96 cells spanning $Y \in \{0.3, 0.5, 0.7\}$ and `actual_amount` vs. `causal_adv20`) comparing baseline QP (`E0`), `10%` POV cap (`E1`), quadratic impact QP (`E2`), and 3/2 power-cone SOCP (`E3`/`E4`):

| CSI 1000 Blended QP (`2019–2024`, 1x Fee + Ex-Post Impact `Y=0.5`) | `¥100M` AUM (Net Ex / IR / Drag) | `¥500M` AUM (Net Ex / IR / Drag) | `¥2B` AUM (Net Ex / IR / Drag) | `¥5B` AUM (Net Ex / IR / Drag) | `¥5B` P99 POV Cut | Mean Solve | Criteria 1–2 |
|---|---:|---:|---:|---:|---:|---:|---|
| `E0` Baseline QP (No Impact Term) | +12.78% / 2.54 / 127 bps | +10.92% / 2.18 / 284 bps | +7.63% / 1.52 / 568 bps | +3.91% / 0.76 / 899 bps | — | — | Anchor |
| `E1` Hard `10%` POV Cap Only | +12.78% / 2.54 / 127 bps | +11.02% / 2.20 / 270 bps | +8.93% / 1.83 / 387 bps | +7.73% / 1.62 / 395 bps | -84.3% | 137 ms | Pass |
| **`E2` Quadratic Impact QP (Winner)** | **+12.30% / 2.50 / 79 bps** | **+10.90% / 2.30 / 96 bps** | **+10.74% / 2.38 / 99 bps** | **+9.89% / 2.29 / 98 bps** | **-94.1%** | **134 ms** | **Pass** |
| `E3` 3/2 Power-Cone SOCP | +11.23% / 2.36 / 43 bps | +10.98% / 2.40 / 54 bps | +9.78% / 2.24 / 62 bps | +9.14% / 2.17 / 69 bps | -93.9% | 207 ms | Fail (Low-AUM) |

   - **Occam's Razor takeaway**: Under `¥5B` AUM, baseline QP net excess collapses from `+12.78%` (`IR 2.54`) to `+3.91%` (`IR 0.76`). The simpler **Quadratic Impact QP (`E2`)** restores net excess to **`+9.89%` (`IR 2.29`, `+1.53` IR recovery)**, cuts impact drag from `899 bps/yr` to `98 bps/yr`, trims P99 POV by `94.1%`, solves faster (`134 ms` vs. `207 ms`), and preserves low-AUM `¥100M` IR (`2.50` vs. `2.54`), outperforming the heavier 3/2 power-cone SOCP (`E3`, which over-penalized `¥100M` to `IR 2.36` and failed the low-AUM non-degradation criterion).

---

## 2. Research Methodology

1. **Strict PIT Data Alignment & Total Return Benchmark (`pit_guard.py`)**:
   - Aligns financial statements strictly by filing/announcement date (`ann_date <= trade_date`, never fiscal period-end `end_date`), handling restatements cleanly with audited zero lookahead.
   - Builds Total Return (`TR`) benchmarks via daily constituent weight drift from PIT snapshots (`snapshot_date < trade_date`) and total-return (split- and dividend-adjusted) stock returns, removing the `1.3%–2.0%/yr` upward bias in measured excess return caused by omitting dividends in spot price indices (`0.9996+` daily correlation with official price indices).
2. **Signal Screening & Purged Walk-Forward Validation (`signal_eval.py`)**:
   - Evaluates daily cross-sectional Spearman `RankIC`, Newey-West autocorrelation-adjusted $t$-statistics for overlapping multi-day horizons, IC decay curves, rank autocorrelation half-life, and quantile monotonicity (distinguishing monotonic factors suited to linear scoring from non-monotonic/tail-reversal features better suited for tree models).
   - Enforces strictly causal **Purged + Embargo Walk-Forward** splits (`train_end + purge_gap < val_start`) to prevent label-window leakage.
3. **8 Barra-Style PIT Exposures & Exact $O(T^2 N)$ Ledoit-Wolf Shrinkage Covariance (`risk_model.py`)**:
   - Builds 8 strictly causal, Barra-style exposures (`Size_Large`, `Liq_High`, `Value_BP`, `DivYield`, `Mom120`, `Rev20`, `Vol60`, `Beta120`), each cross-sectionally winsorized at `MAD-3σ` and Z-scored, without relying on static (non-PIT) industry tables.
   - Exploits the shrunk sample covariance structure (scaled identity plus rank-$T$ sample outer product) via the $T \times T$ Gram matrix $G = R R^\top$ to compute exact full-rank positive-definite Ledoit-Wolf (2004) shrinkage covariance in $O(T^2 N)$ time (matching dense $N \times N$ covariance to `< 1e-10`), keeping convex QP solves fast for $N = 1,000+$ constituents.
4. **Fixed-Hyperparameter Benchmark-Anchored Convex QP (`qp_optimizer.py`)**:
   - Solves the convex QP with fixed hyperparameters (zero in-sample grid search over risk or turnover penalties):
     $$\max_{w}\; \alpha_{\text{ann}}^\top w - \frac{\gamma}{2} \cdot 252 \cdot (w - w_b)^\top \hat{\Sigma}_{\text{LW}} (w - w_b) - \lambda_{\text{turn}} \|w - w_{\text{prev}}\|_1$$
   - Subject to `95%` equity weight, single-stock active/absolute caps, 8 Barra-style active exposure constraints (`±0.25σ` on core styles `Size_Large, Beta120, Vol60, Liq_High`; `±0.35σ` on secondary styles `Value_BP, Mom120, Rev20, DivYield`), constituent weight floor, causal limit-up/down & suspension locks, and deterministic infeasibility fallback (`CLARABEL` primary, `OSQP` secondary).
5. **Index-Futures Market-Neutral Hedging (`futures_hedge.py`)**:
   - Evaluates long active alpha against `TR` while settling the short index-futures leg against the spot Price Index (avoiding double-counting expected dividends already priced into futures basis), incorporating margin capital dilution ($K = 1 + 0.15 \times 0.95 = 1.1425$):
     $$r_{\text{neutral}}(t) = \frac{r_{\text{long}}(t) - h \cdot r_{\text{idx,price}}(t) - h \cdot d_{\text{ann}} / 252}{1 + m \cdot h}$$
     where $h = 0.95$ is the hedge ratio matching equity weight, $m = 0.15$ is the futures margin rate, and $d_{\text{ann}}$ is the annualized futures discount.
   - Stress-tests `0%, 4%, 6%, and 8%` annualized discounts and solves exact breakeven discounts for `Ann. Return = 0%` (`BE_0`) and `Sharpe = 1.0`.
6. **Multiple-Testing Statistical Audit (`stats_audit.py`)**:
   - Implements Newey-West lag-5 Bartlett Variance Inflation Factor (`NW-VIF`), effective sample size $T_{\text{eff}} = T / \text{VIF}$, Lo/Mertens skewness-kurtosis Sharpe standard errors, Probabilistic Sharpe Ratio (`PSR`), Deflated Sharpe Ratio (`DSR`), max independent trials $N^*$ at `DSR = 0.95`, and Benjamini-Hochberg FDR (`BH-q`).

---

## 3. Open-Source Core Code & Reproducibility

> **Open-Source vs. Private IP Boundary**
> - **Included here**: Clean, tested implementations of all six methodology modules above, 22 unit tests verifying numerical equivalence (e.g., $O(T^2 N)$ vs. dense Ledoit-Wolf `< 1e-10`) and PIT invariants, plus a self-contained synthetic-data CLI verification script (`examples/run_synthetic_demo.py`).
> - **Withheld (private)**: Proprietary alpha factor formulas & component weights, 92-feature ML specification & trained LightGBM binaries, vendor API credentials, and raw market databases.

```text
a-share-quant-qp-showcase/
├── docs/figures/empirical_csi1000_research_summary.png  # Audited 2019–2026.09 empirical 3-panel summary
├── src/quant_qp_showcase/
│   ├── pit_guard.py          # Strict PIT disclosure alignment & PIT TR benchmark construction
│   ├── signal_eval.py        # RankIC / NW-t, IC decay, quantile monotonicity & Purged WF splits
│   ├── risk_model.py         # 8 Barra-style PIT exposures & exact O(T^2 N) Ledoit-Wolf shrinkage
│   ├── qp_optimizer.py       # Benchmark-anchored convex QP with style constraints & trading locks
│   ├── futures_hedge.py      # IM/IC futures market-neutral hedge accounting & BE_0 solver
│   └── stats_audit.py        # NW-VIF, PSR, DSR, max trials N*, BH-FDR & Bonferroni
├── examples/
│   └── run_synthetic_demo.py # Self-contained synthetic CLI sanity check (<2s, zero external data)
├── tests/                    # 22 pytest unit tests covering all 6 modules
└── .github/workflows/ci.yml  # Automated test & CLI verification
```

### Quickstart

```bash
pip install -e ".[dev]"
pytest -v                              # Run all 22 numerical & PIT invariant tests
python examples/run_synthetic_demo.py  # Run end-to-end synthetic verification (<2s)
```

---

## 4. License

MIT License — see [LICENSE](LICENSE).
