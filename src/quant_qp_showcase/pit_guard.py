"""Strict Point-in-Time (PIT) alignment guards and Benchmark Total Return (TR) reconstruction.

Guarantees:
1. Zero-lookahead financial panel alignment: every cell ``(trade_date, symbol)``
   uses strictly the most recent disclosure with ``ann_date <= trade_date`` (preferring
   latest ``end_date`` then latest ``ann_date``), auditing ``pit_max_lookahead_days == 0``.
2. Holdout isolation guard (Burn-and-Advance protocol): rejects unauthorized dates
   beyond the frozen development cutoff unless an explicit authorization token is provided.
3. Pure SH/SZ universe hygiene: excludes non-SH/SZ venues (e.g., ``.BJ``).
4. Strictly causal PIT benchmark daily drifted weights and dividend-inclusive
   Total Return (TR) construction from total-return (split- and dividend-adjusted)
   close prices and periodic constituent weight snapshots (strictly
   ``snapshot_date < trade_date``), paired with spot price-index correlation
   diagnostics.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import re
from typing import Any

import numpy as np
import pandas as pd

ANNUALIZATION_SESSIONS: int = 252
DEFAULT_DEV_CUTOFF_DATE: str = "2024-12-31"
_SHSZ_CODE_RE = re.compile(r"^[0-9]{6}\.(SH|SZ)$")


class HoldoutIsolationError(PermissionError):
    """Raised when an unauthorized computation attempts to access holdout dates."""


def is_shsz_code(code: str) -> bool:
    """Return True iff ``code`` is a canonical Shanghai or Shenzhen equity code (``XXXXXX.SH/SZ``)."""
    return bool(_SHSZ_CODE_RE.fullmatch(str(code).strip().upper()))


def enforce_dev_date_cutoff(
    date_value: str | pd.Timestamp,
    *,
    field_name: str = "date",
    max_dev_date: str = DEFAULT_DEV_CUTOFF_DATE,
    allow_holdout: bool = False,
) -> pd.Timestamp:
    """Enforce development/holdout boundary unless explicitly authorized."""
    ts = pd.Timestamp(date_value).normalize()
    cutoff = pd.Timestamp(max_dev_date).normalize()
    if (not allow_holdout) and ts > cutoff:
        raise HoldoutIsolationError(
            f"Holdout isolation violation for {field_name}: {ts.date()} > dev cutoff {cutoff.date()} "
            "without explicit holdout authorization."
        )
    return ts


@dataclass(frozen=True)
class PitAlignmentResult:
    """Result of strict point-in-time financial panel alignment with zero-lookahead audit."""

    values: pd.DataFrame               # (trade_date x symbol) aligned panel
    pit_max_lookahead_days: int        # strictly 0 when causal
    rows_dropped_post_cutoff: int      # disclosures strictly after max_dev_date filtered out
    populated_cells: int


def align_pit_financial_panel(
    disclosures: pd.DataFrame,
    trading_calendar: pd.DatetimeIndex,
    symbols: Sequence[str],
    *,
    value_col: str,
    symbol_col: str = "ts_code",
    ann_date_col: str = "ann_date",
    end_date_col: str = "end_date",
    max_dev_date: str = DEFAULT_DEV_CUTOFF_DATE,
    allow_holdout: bool = False,
) -> PitAlignmentResult:
    """Align irregular financial disclosures onto ``(trading_calendar x symbols)`` strictly PIT.

    For each ``(trade_date, symbol)``, selects the observation with:
    - ``ann_date <= trade_date`` (zero lookahead into future announcements),
    - among visible announcements, the latest fiscal ``end_date``, breaking ties
      by the latest ``ann_date`` (capturing restatements/amendments once announced).
    """
    cal = pd.DatetimeIndex(pd.to_datetime(trading_calendar), name="trade_date").normalize().sort_values()
    if len(cal) > 0:
        enforce_dev_date_cutoff(
            cal[-1],
            field_name="trading_calendar.max",
            max_dev_date=max_dev_date,
            allow_holdout=allow_holdout,
        )

    sym_list = [str(s).strip().upper() for s in symbols]
    bad = [s for s in sym_list if not is_shsz_code(s)]
    if bad:
        raise ValueError(f"Pure SH/SZ hygiene violation: {len(bad)} invalid codes (sample={bad[:5]})")
    cols = pd.Index(sorted(set(sym_list)), dtype="object", name="ts_code")

    required = {symbol_col, ann_date_col, end_date_col, value_col}
    missing = required - set(disclosures.columns)
    if missing:
        raise ValueError(f"disclosures missing required columns: {sorted(missing)}")

    out = np.full((len(cal), len(cols)), np.nan, dtype=np.float64)
    if len(cal) == 0 or len(cols) == 0 or disclosures.empty:
        df = pd.DataFrame(out, index=cal, columns=cols, dtype=np.float64)
        return PitAlignmentResult(
            values=df,
            pit_max_lookahead_days=0,
            rows_dropped_post_cutoff=0,
            populated_cells=0,
        )

    work = disclosures[[symbol_col, ann_date_col, end_date_col, value_col]].copy()
    work[symbol_col] = work[symbol_col].astype(str).str.strip().str.upper()
    work[ann_date_col] = pd.to_datetime(work[ann_date_col], errors="coerce").dt.normalize()
    work[end_date_col] = pd.to_datetime(work[end_date_col], errors="coerce").dt.normalize()
    work[value_col] = pd.to_numeric(work[value_col], errors="coerce")
    work = work.dropna(subset=[symbol_col, ann_date_col, end_date_col, value_col])

    cutoff_ts = pd.Timestamp(max_dev_date).normalize()
    rows_dropped_post_cutoff = 0
    if not allow_holdout:
        post_mask = work[ann_date_col] > cutoff_ts
        rows_dropped_post_cutoff = int(post_mask.sum())
        work = work.loc[~post_mask]

    sym_to_idx = {s: i for i, s in enumerate(cols)}
    work = work.loc[work[symbol_col].isin(sym_to_idx)]

    cal_ns = np.asarray(cal.to_numpy(dtype="datetime64[ns]")).view(np.int64)
    max_lookahead_days = 0
    day_ns = 86_400_000_000_000

    for sym, grp in work.groupby(symbol_col, sort=False):
        col_idx = sym_to_idx[str(sym)]
        # Process disclosures in chronological announcement order.
        ordered = grp.sort_values([ann_date_col, end_date_col], kind="mergesort")
        ann_ns = np.asarray(ordered[ann_date_col].to_numpy(dtype="datetime64[ns]")).view(np.int64)
        end_ns = np.asarray(ordered[end_date_col].to_numpy(dtype="datetime64[ns]")).view(np.int64)
        vals = ordered[value_col].to_numpy(dtype=np.float64)

        # Keep only records that advance fiscal end_date or restate the current latest end_date.
        eff_ann: list[int] = []
        eff_val: list[float] = []
        best_end = np.iinfo(np.int64).min
        for a_ns, e_ns, v in zip(ann_ns, end_ns, vals, strict=True):
            if e_ns >= best_end:
                best_end = int(e_ns)
                if eff_ann and eff_ann[-1] == int(a_ns):
                    eff_val[-1] = float(v)
                else:
                    eff_ann.append(int(a_ns))
                    eff_val.append(float(v))

        if not eff_ann:
            continue

        eff_ann_arr = np.asarray(eff_ann, dtype=np.int64)
        eff_val_arr = np.asarray(eff_val, dtype=np.float64)
        pos = np.searchsorted(eff_ann_arr, cal_ns, side="right") - 1
        valid_pos = pos >= 0
        if bool(valid_pos.any()):
            chosen_ann = eff_ann_arr[pos[valid_pos]]
            lookahead = int(np.max((chosen_ann - cal_ns[valid_pos]) // day_ns))
            max_lookahead_days = max(max_lookahead_days, max(0, lookahead))
            out[valid_pos, col_idx] = eff_val_arr[pos[valid_pos]]

    df = pd.DataFrame(out, index=cal, columns=cols, dtype=np.float64)
    return PitAlignmentResult(
        values=df,
        pit_max_lookahead_days=int(max_lookahead_days),
        rows_dropped_post_cutoff=int(rows_dropped_post_cutoff),
        populated_cells=int(np.isfinite(out).sum()),
    )


@dataclass(frozen=True)
class PitBenchmarkResult:
    """Strictly causal PIT daily drifted benchmark weights and TR/Price return series."""

    index_code: str
    weights_start_of_day: pd.DataFrame  # uses snapshot s < t and returns <= t-1
    weights_eod: pd.DataFrame           # uses snapshot s < t and returns <= t
    daily_returns: pd.DataFrame         # columns: tr_close_ret, price_idx_ret, priced_weight_coverage
    audit: dict[str, Any]


def _safe_pearson_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 2 or len(y) != len(x):
        return None
    if float(np.ptp(x)) <= 0.0 or float(np.ptp(y)) <= 0.0:
        return None
    val = float(np.corrcoef(x, y)[0, 1])
    return val if math.isfinite(val) else None


def _annualized_return(ret: pd.Series, ann_factor: float = float(ANNUALIZATION_SESSIONS)) -> float | None:
    arr = ret.dropna().to_numpy(dtype=np.float64)
    if len(arr) == 0:
        return None
    gross = float(np.prod(1.0 + arr))
    if not math.isfinite(gross) or gross <= 0.0:
        return None
    return float(gross ** (ann_factor / float(len(arr))) - 1.0)


def build_pit_benchmark_weights_and_tr(
    index_code: str,
    constituent_snapshots: pd.DataFrame,
    price_index_close: pd.Series,
    post_adj_close_wide: pd.DataFrame,
    trading_calendar: pd.DatetimeIndex,
    *,
    max_dev_date: str = DEFAULT_DEV_CUTOFF_DATE,
    allow_holdout: bool = False,
) -> PitBenchmarkResult:
    """Reconstruct strictly causal PIT drifted benchmark weights and dividend-inclusive TR.

    Causality contract (``pit_max_lookahead_days == 0``):
    - On trading day ``t``, only constituent snapshots with ``snapshot_date < t`` are visible.
    - When a new snapshot ``s`` becomes visible on day ``t``, start-of-day weights reset to the
      normalized snapshot weights ``w_snap(s)`` (summing to 1.0).
    - Between snapshots, start-of-day weights equal prior close's drifted weights ``w_eod(t-1)``.
    - Daily constituent returns use post-adjusted ``close_ffill(t) / close_ffill(t-1) - 1``
      (suspended days freeze at ``0.0`` and resumption days realize the full gap).
    - Reconstructed Total Return: ``R_TR(t) = sum_i w_start(t)_i * r_i(t)``.
    - End-of-day drifted weights: ``w_eod(t)_i = w_start(t)_i * (1 + r_i(t)) / (1 + R_TR(t))``.
    """
    cal = pd.DatetimeIndex(pd.to_datetime(trading_calendar), name="trade_date").normalize().sort_values()
    if len(cal) < 2:
        raise ValueError("trading_calendar requires at least 2 sessions")
    enforce_dev_date_cutoff(
        cal[-1],
        field_name=f"benchmark.{index_code}.max_date",
        max_dev_date=max_dev_date,
        allow_holdout=allow_holdout,
    )

    required_cols = {"snapshot_date", "ts_code", "weight"}
    missing = required_cols - set(constituent_snapshots.columns)
    if missing:
        raise ValueError(f"constituent_snapshots missing columns: {sorted(missing)}")

    snaps = constituent_snapshots[["snapshot_date", "ts_code", "weight"]].copy()
    snaps["snapshot_date"] = pd.to_datetime(snaps["snapshot_date"]).dt.normalize()
    snaps["ts_code"] = snaps["ts_code"].astype(str).str.strip().str.upper()
    snaps["weight"] = pd.to_numeric(snaps["weight"], errors="coerce")
    snaps = snaps.dropna(subset=["snapshot_date", "ts_code", "weight"])
    snaps = snaps.loc[snaps["weight"] > 0.0]

    bad_codes = [c for c in snaps["ts_code"].unique() if not is_shsz_code(c)]
    if bad_codes:
        raise ValueError(f"Pure SH/SZ violation in snapshots: {len(bad_codes)} invalid codes")

    if not allow_holdout:
        snaps = snaps.loc[snaps["snapshot_date"] <= pd.Timestamp(max_dev_date).normalize()]

    snap_dates = sorted(snaps["snapshot_date"].unique())
    if not snap_dates:
        raise ValueError("No valid constituent snapshots available")

    all_codes = pd.Index(sorted(snaps["ts_code"].unique()), dtype="object", name="ts_code")
    code_to_col = {c: j for j, c in enumerate(all_codes)}
    n_codes = len(all_codes)

    snap_vectors: dict[pd.Timestamp, np.ndarray] = {}
    for s_dt, grp in snaps.groupby("snapshot_date", sort=True):
        vec = np.zeros(n_codes, dtype=np.float64)
        for code, w in zip(grp["ts_code"], grp["weight"], strict=True):
            vec[code_to_col[str(code)]] += float(w)
        total = float(vec.sum())
        if total > 0.0:
            snap_vectors[pd.Timestamp(s_dt)] = vec / total

    # Align post-adjusted closes on the union of close index and calendar for causal ffill.
    close_df = post_adj_close_wide.copy()
    close_df.index = pd.DatetimeIndex(pd.to_datetime(close_df.index), name="trade_date").normalize()
    close_df = close_df.sort_index()
    union_dates = pd.DatetimeIndex(close_df.index.union(cal)).sort_values()
    close_pos = close_df.reindex(index=union_dates, columns=all_codes).astype(np.float64)
    close_pos = close_pos.where(np.isfinite(close_pos) & (close_pos > 0.0))
    close_ffill = close_pos.ffill()
    with np.errstate(divide="ignore", invalid="ignore"):
        ret_ffill = close_ffill / close_ffill.shift(1) - 1.0
    ret_cal = ret_ffill.reindex(index=cal).to_numpy(dtype=np.float64)

    # Price index close-to-close return for cross-check.
    px = price_index_close.copy()
    px.index = pd.DatetimeIndex(pd.to_datetime(px.index), name="trade_date").normalize()
    px = px.sort_index().astype(np.float64)
    px_ret = (px / px.shift(1) - 1.0).reindex(index=cal).to_numpy(dtype=np.float64)

    # Strict snapshot_date < trade_date visibility.
    snap_ns = np.asarray(pd.DatetimeIndex(snap_dates).to_numpy(dtype="datetime64[ns]")).view(np.int64)
    cal_ns = np.asarray(cal.to_numpy(dtype="datetime64[ns]")).view(np.int64)
    # searchsorted(..., side="left") - 1 gives strictly snapshot_date < trade_date.
    vis_idx = np.searchsorted(snap_ns, cal_ns, side="left") - 1

    eff_positions = np.flatnonzero(vis_idx >= 0)
    if len(eff_positions) == 0:
        raise ValueError("No trading dates strictly after the earliest constituent snapshot")

    eff_dates = cal[eff_positions]
    m_eff = len(eff_positions)
    w_start_mat = np.zeros((m_eff, n_codes), dtype=np.float64)
    w_eod_mat = np.zeros((m_eff, n_codes), dtype=np.float64)
    tr_ret_arr = np.full(m_eff, np.nan, dtype=np.float64)
    pr_ret_arr = np.full(m_eff, np.nan, dtype=np.float64)
    cov_arr = np.zeros(m_eff, dtype=np.float64)

    prev_snap_idx = -1
    w_prev_eod: np.ndarray | None = None
    max_lookahead_days = 0
    day_ns = 86_400_000_000_000

    for row_i, cal_i in enumerate(eff_positions):
        s_idx = int(vis_idx[cal_i])
        s_dt = snap_dates[s_idx]
        lookahead = int((snap_ns[s_idx] - cal_ns[cal_i]) // day_ns)
        max_lookahead_days = max(max_lookahead_days, max(0, lookahead))

        if s_idx != prev_snap_idx or w_prev_eod is None:
            w_sod = snap_vectors[s_dt].copy()
            prev_snap_idx = s_idx
        else:
            w_sod = w_prev_eod.copy()

        r_day = ret_cal[cal_i]
        priced = np.isfinite(r_day)
        priced_weight = float(w_sod[priced].sum())
        cov_arr[row_i] = priced_weight
        r_safe = np.where(priced, r_day, 0.0)

        r_tr = float(np.dot(w_sod, r_safe))
        w_unnorm = w_sod * (1.0 + r_safe)
        denom = float(w_unnorm.sum())
        w_eod = (w_unnorm / denom) if denom > 1e-12 else w_sod.copy()

        w_start_mat[row_i] = w_sod
        w_eod_mat[row_i] = w_eod
        tr_ret_arr[row_i] = r_tr
        pr_ret_arr[row_i] = px_ret[cal_i]
        w_prev_eod = w_eod

    w_start_df = pd.DataFrame(w_start_mat, index=eff_dates, columns=all_codes, dtype=np.float64)
    w_eod_df = pd.DataFrame(w_eod_mat, index=eff_dates, columns=all_codes, dtype=np.float64)
    daily_df = pd.DataFrame(
        {
            "tr_close_ret": tr_ret_arr,
            "price_idx_ret": pr_ret_arr,
            "priced_weight_coverage": cov_arr,
        },
        index=eff_dates,
    )

    valid_pair = daily_df.dropna(subset=["tr_close_ret", "price_idx_ret"])
    corr = _safe_pearson_corr(
        valid_pair["tr_close_ret"].to_numpy(dtype=np.float64),
        valid_pair["price_idx_ret"].to_numpy(dtype=np.float64),
    )
    tr_ann = _annualized_return(valid_pair["tr_close_ret"])
    pr_ann = _annualized_return(valid_pair["price_idx_ret"])
    spread_ann = (tr_ann - pr_ann) if (tr_ann is not None and pr_ann is not None) else None

    audit: dict[str, Any] = {
        "index_code": index_code,
        "sessions": int(len(eff_dates)),
        "pit_max_lookahead_days": int(max_lookahead_days),
        "pearson_corr_tr_vs_price": round(corr, 6) if corr is not None else None,
        "tr_annualized_return": round(tr_ann, 6) if tr_ann is not None else None,
        "price_annualized_return": round(pr_ann, 6) if pr_ann is not None else None,
        "annualized_dividend_spread": round(spread_ann, 6) if spread_ann is not None else None,
        "mean_priced_weight_coverage": round(float(daily_df["priced_weight_coverage"].mean()), 6),
        "min_priced_weight_coverage": round(float(daily_df["priced_weight_coverage"].min()), 6),
    }

    return PitBenchmarkResult(
        index_code=index_code,
        weights_start_of_day=w_start_df,
        weights_eod=w_eod_df,
        daily_returns=daily_df,
        audit=audit,
    )
