"""
analytics.py
─────────────────────────────────────────────────────────────────────
Pure calculation helpers for the Portfolio Analytics Dashboard.
No Streamlit code lives here, so every function can be tested on its own.

Contents
────────
• Date parsing with format detection + data quality checks
• Frequency detection (daily / weekly / monthly / quarterly)
• Risk-free rate handling (fixed rate or uploaded history)
• Portfolio metrics (CAGR, Std, Sharpe, Sortino, Calmar, Max DD …)
• Benchmark-relative metrics (beta, alpha, tracking error, IR, capture)
• Trailing returns (1M … 5Y, YTD, since inception)
• Rolling metrics on a monthly (or quarterly) base
─────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from logger import get_logger

log = get_logger(__name__)

# Periods per year for each data frequency
FREQ_FACTORS = {
    'Daily (trading days)': 252,
    'Daily (calendar days)': 365,
    'Weekly': 52,
    'Monthly': 12,
    'Quarterly': 4,
}


# ═════════════════════════════════════════════════════════════════════
# DATE PARSING + DATA CHECKS
# ═════════════════════════════════════════════════════════════════════

@dataclass
class DataReport:
    """Collects data-check messages to show the user."""
    ok: list = field(default_factory=list)       # ✅ things that look fine
    warnings: list = field(default_factory=list)  # ⚠️ things the user should know
    errors: list = field(default_factory=list)    # ❌ things that stop the app
    date_format_used: str = ''

    def add_ok(self, msg):
        self.ok.append(msg)

    def add_warn(self, msg):
        log.warning("Data check: %s", msg)
        self.warnings.append(msg)

    def add_error(self, msg):
        log.error("Data check: %s", msg)
        self.errors.append(msg)


_SPLIT = re.compile(r'[/\-. ]')


def _guess_string_date_order(values: pd.Series) -> tuple[str, bool]:
    """
    Look at text dates like '05/03/2021' and decide the order.
    Returns (order, ambiguous) where order is 'dayfirst', 'monthfirst' or 'yearfirst'.
    """
    first_big, second_big, year_first = False, False, False
    seen = 0
    for v in values.astype(str).str.strip().head(500):
        parts = [p for p in _SPLIT.split(v.split(' ')[0]) if p]
        if len(parts) < 3 or not all(p.isdigit() for p in parts[:3]):
            continue
        seen += 1
        a, b = int(parts[0]), int(parts[1])
        if len(parts[0]) == 4:
            year_first = True
            break
        if a > 12:
            first_big = True
        if b > 12:
            second_big = True
    if year_first:
        return 'yearfirst', False
    if first_big and not second_big:
        return 'dayfirst', False
    if second_big and not first_big:
        return 'monthfirst', False
    # Nothing above 12 in either position (or a mix) → cannot tell.
    # If no numeric dates were seen at all (e.g. '31 Jan 2020'), the order does not matter.
    return 'dayfirst', seen > 0


def parse_dates(raw: pd.Series, date_format: str, report: DataReport) -> pd.Series:
    """
    Turn the first column of the file into dates.

    date_format: 'Auto' | 'Day first (DD/MM/YYYY)' | 'Month first (MM/DD/YYYY)'
    Handles real Excel dates, Excel serial numbers (e.g. 45291) and text dates.
    Returns a Series of Timestamps (NaT where a value could not be read).
    """
    s = raw.copy()

    # 1. Already real dates (Excel date cells)
    if pd.api.types.is_datetime64_any_dtype(s):
        report.date_format_used = 'Excel dates'
        return pd.to_datetime(s, errors='coerce')

    # 2. Mixed object column: some cells may already be datetime objects
    as_num = pd.to_numeric(s, errors='coerce')
    num_share = as_num.notna().mean() if len(s) else 0

    # 3. Excel serial numbers (days since 1899-12-30)
    if num_share > 0.8 and as_num.dropna().between(10000, 80000).mean() > 0.95:
        report.date_format_used = 'Excel serial numbers'
        report.add_warn("Dates were stored as Excel numbers (e.g. 45291). They were converted to real dates.")
        return pd.to_datetime(as_num, unit='D', origin='1899-12-30', errors='coerce')

    # 4. Text dates
    text = s.astype(str).str.strip()
    guess, guess_ambiguous = _guess_string_date_order(text)
    if date_format.startswith('Day'):
        order, ambiguous = 'dayfirst', False
    elif date_format.startswith('Month'):
        order, ambiguous = 'monthfirst', False
    else:
        order, ambiguous = guess, guess_ambiguous

    if date_format != 'Auto' and not guess_ambiguous and guess in ('dayfirst', 'monthfirst') and guess != order:
        report.add_warn(
            f"You chose **{date_format}**, but the dates in the file look "
            f"**{'Day first (DD/MM/YYYY)' if guess == 'dayfirst' else 'Month first (MM/DD/YYYY)'}**. "
            "Some dates may be read wrongly — consider switching back to Auto."
        )

    if order == 'yearfirst':
        parsed = pd.to_datetime(text, errors='coerce', yearfirst=True, format='mixed')
        report.date_format_used = 'Year first (YYYY-MM-DD)'
    else:
        parsed = pd.to_datetime(text, errors='coerce', dayfirst=(order == 'dayfirst'), format='mixed')
        report.date_format_used = 'Day first (DD/MM/YYYY)' if order == 'dayfirst' else 'Month first (MM/DD/YYYY)'

    # Some cells may have been real datetime objects inside an object column
    is_dt_obj = s.map(lambda x: isinstance(x, (pd.Timestamp, np.datetime64)) or hasattr(x, 'year'))
    if is_dt_obj.any():
        parsed[is_dt_obj] = pd.to_datetime(s[is_dt_obj], errors='coerce')

    if ambiguous and date_format == 'Auto' and not is_dt_obj.all():
        report.add_warn(
            "The date format is unclear (no day above 12 in any date). "
            "The app assumed **DD/MM/YYYY**. If that is wrong, change *Date format* in Data settings."
        )
    return parsed


def prepare_data(raw: pd.DataFrame, date_format: str = 'Auto') -> tuple[pd.DataFrame, DataReport]:
    """
    Clean the uploaded sheet: parse dates, coerce numbers, and run checks.
    First column = dates, other columns = NAV / index values.
    """
    report = DataReport()

    if raw is None or raw.shape[1] < 2:
        report.add_error("The file needs at least two columns: Date in the first column, then one or more NAV columns.")
        return pd.DataFrame(), report

    raw = raw.copy()
    raw.columns = [str(c).strip() for c in raw.columns]
    date_col = raw.columns[0]

    # Drop rows that are completely empty
    raw = raw.dropna(how='all')

    dates = parse_dates(raw[date_col], date_format, report)

    bad = dates.isna() & raw[date_col].notna()
    if bad.any():
        examples = ', '.join(str(v)[:25] for v in raw.loc[bad, date_col].head(3))
        if bad.mean() > 0.5:
            report.add_error(
                f"Most values in the first column ('{date_col}') are not dates (e.g. {examples}). "
                "The first column must hold dates."
            )
            return pd.DataFrame(), report
        report.add_warn(f"{int(bad.sum())} row(s) had a date that could not be read and were removed (e.g. {examples}).")

    df = raw.drop(columns=[date_col])
    df.index = pd.DatetimeIndex(dates)
    df = df[df.index.notna()]
    df.index.name = 'Date'

    # Numbers: anything that is not a number becomes empty
    before_na = df.isna().sum()
    df = df.apply(pd.to_numeric, errors='coerce')
    added_na = (df.isna().sum() - before_na)
    for c, n in added_na.items():
        if n > 0:
            report.add_warn(f"'{c}': {int(n)} cell(s) were not numbers and were treated as empty.")

    # Columns with no data at all
    empty_cols = [c for c in df.columns if df[c].notna().sum() == 0]
    if empty_cols:
        report.add_warn(f"Empty column(s) removed: {', '.join(empty_cols[:5])}{' …' if len(empty_cols) > 5 else ''}.")
        df = df.drop(columns=empty_cols)

    # Unnamed columns from Excel
    unnamed = [c for c in df.columns if c.lower().startswith('unnamed')]
    if unnamed and len(unnamed) == len(df.columns):
        report.add_error(
            "None of the NAV columns has a name — usually a **title or note row sits above the column names**. "
            "Delete the rows above the header so row 1 holds: Date, portfolio names…"
        )
        return pd.DataFrame(), report
    if unnamed:
        report.add_warn(f"{len(unnamed)} column(s) have no header name (shown as 'Unnamed…'). Add names in the file for clearer charts.")

    df = df.dropna(how='all')

    if df.empty or df.shape[1] == 0:
        report.add_error("No NAV values were found after cleaning the file.")
        return pd.DataFrame(), report
    if len(df) < 3:
        report.add_error(f"Only {len(df)} usable date(s) were found. The file needs at least 3 rows of dates with NAVs.")
        return pd.DataFrame(), report

    # Sort order
    if not df.index.is_monotonic_increasing:
        df = df.sort_index()
        report.add_ok("Dates were not in order, so they were sorted from oldest to newest.")

    # Duplicate dates
    dup = df.index.duplicated(keep='last')
    if dup.any():
        dup_dates = ', '.join(d.strftime('%d %b %Y') for d in df.index[dup][:3])
        report.add_warn(f"{int(dup.sum())} duplicate date(s) found (e.g. {dup_dates}). The last row for each date was kept.")
        df = df[~dup]

    # Future dates
    today = pd.Timestamp.today().normalize()
    future = df.index > today
    if future.any():
        report.add_warn(f"{int(future.sum())} date(s) are in the future (latest: {df.index.max().strftime('%d %b %Y')}). Please check the file.")

    # Very old / odd dates
    if df.index.min() < pd.Timestamp('1950-01-01'):
        report.add_warn(f"The earliest date is {df.index.min().strftime('%d %b %Y')}, which looks wrong. Check the date format.")

    # Non-positive NAVs
    for c in df.columns:
        nonpos = (df[c] <= 0).sum()
        if nonpos:
            report.add_warn(f"'{c}': {int(nonpos)} value(s) are zero or negative. NAVs should be positive; those rows are ignored in metrics.")

    # Gaps inside a series (missing values between first and last NAV)
    for c in df.columns:
        s = df[c]
        core = s.loc[s.first_valid_index():s.last_valid_index()]
        n_missing = int(core.isna().sum())
        if n_missing:
            report.add_warn(f"'{c}': {n_missing} missing value(s) inside its history. Those dates are skipped.")

    # Big gaps between dates
    if len(df) > 3:
        gaps = pd.Series(df.index).diff().dt.days.dropna()
        med = gaps.median()
        big = gaps[gaps > max(5 * med, med + 10)]
        if len(big):
            idx = big.index[:3]
            desc = ', '.join(
                f"{df.index[i - 1].strftime('%d %b %Y')} → {df.index[i].strftime('%d %b %Y')}" for i in idx
            )
            report.add_warn(f"{len(big)} unusually large gap(s) between dates (e.g. {desc}).")

    report.add_ok(
        f"Read {len(df):,} dates from {df.index.min().strftime('%d %b %Y')} to "
        f"{df.index.max().strftime('%d %b %Y')} · format: {report.date_format_used}."
    )
    report.add_ok(f"Found {df.shape[1]} data column(s).")
    return df, report


def read_table(file_bytes: bytes, filename: str, sheet_name=0) -> pd.DataFrame:
    """Read a CSV / Excel file without any date parsing (raw values)."""
    if filename.lower().endswith('.csv'):
        return pd.read_csv(io.BytesIO(file_bytes))
    return pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet_name)


# ═════════════════════════════════════════════════════════════════════
# FREQUENCY
# ═════════════════════════════════════════════════════════════════════

def detect_frequency(dates: pd.DatetimeIndex) -> tuple[str, float]:
    """
    Detect data frequency from the median gap between dates.
    Returns (label from FREQ_FACTORS, median gap in days).
    """
    if len(dates) < 3:
        return 'Monthly', np.nan

    gaps = pd.Series(dates).diff().dt.days.dropna()
    med = float(gaps.median())

    if med <= 4:
        years = (dates[-1] - dates[0]).days / 365.25
        per_year = len(dates) / years if years > 0 else 252
        label = 'Daily (calendar days)' if per_year > 300 else 'Daily (trading days)'
    elif med <= 10:
        label = 'Weekly'
    elif med <= 45:
        label = 'Monthly'
    elif med <= 120:
        label = 'Quarterly'
    else:
        label = 'Quarterly'   # coarser than quarterly is not supported; closest option

    log.info("detect_frequency: median_gap=%.1f days → %s", med, label)
    return label, med


# ═════════════════════════════════════════════════════════════════════
# RISK-FREE RATE
# ═════════════════════════════════════════════════════════════════════

def prepare_rf_series(raw: pd.DataFrame) -> tuple[pd.Series | None, str]:
    """
    Read an uploaded risk-free file: first column = date, second = annual yield.
    Yields can be in percent (6.8) or decimals (0.068).
    Returns (Series of annual decimal yields indexed by date, message).
    """
    rep = DataReport()
    df, rep = prepare_data(raw, 'Auto')
    if rep.errors or df.empty:
        return None, ' '.join(rep.errors) or "Could not read the risk-free file."
    s = df.iloc[:, 0].dropna()
    if s.empty:
        return None, "The risk-free file has no values."
    if s.abs().median() > 1:          # looks like percent
        s = s / 100
    msg = (f"Risk-free history loaded: {len(s):,} values from {s.index.min().strftime('%d %b %Y')} "
           f"to {s.index.max().strftime('%d %b %Y')} (average {s.mean()*100:.2f}%).")
    return s.sort_index(), msg


def rf_per_period(index: pd.DatetimeIndex, rf_const: float, rf_series: pd.Series | None) -> pd.Series:
    """
    Risk-free return earned over each period ending on index[i] (from index[i-1]).
    Uses actual day counts, so it works for any data frequency.
    With a history, the yield known at the start of each period is used;
    dates outside the history use the nearest available value.
    """
    if len(index) < 2:
        return pd.Series(dtype=float)
    idx = pd.DatetimeIndex(index)
    days = pd.Series(idx).diff().dt.days.values[1:]
    starts = idx[:-1]

    if rf_series is not None and len(rf_series):
        y = rf_series.reindex(rf_series.index.union(starts)).sort_index().ffill().bfill()
        annual = y.reindex(starts).values
    else:
        annual = np.full(len(starts), rf_const)

    per = (1 + annual) ** (days / 365.25) - 1
    return pd.Series(per, index=idx[1:])


def annualise_rf(rf_period: pd.Series, years: float) -> float:
    """Compounded risk-free return over the period, expressed per year."""
    if rf_period is None or rf_period.empty or years <= 0:
        return 0.0
    return float((1 + rf_period).prod() ** (1 / years) - 1)


# ═════════════════════════════════════════════════════════════════════
# TEMPLATE METHOD HELPERS
# Ratios follow the team's "Statistical Ratios" Excel template (Risk Return
# Profile report): every ratio is worked out from MONTH-END returns
# (quarter-end for quarterly data), the risk-free rate for each month is the
# annual yield ÷ 12, and average monthly figures are annualised by
# compounding: (1 + average monthly) ^ 12 − 1.
# ═════════════════════════════════════════════════════════════════════

YEAR_DAYS = 365          # CAGR year length, as in the template: (End ÷ Start) ^ (365 ÷ days) − 1


def period_base(nav: pd.Series, ann_factor: int) -> tuple[pd.Series, pd.Series, int]:
    """Month-end NAVs (quarter-end for quarterly data) → (NAVs, period returns, periods per year)."""
    base, ppy, _ = rolling_base(nav, ann_factor)
    return base, base.pct_change().dropna(), ppy


def rf_simple(index: pd.DatetimeIndex, rf_const: float, rf_series: pd.Series | None, ppy: int) -> pd.Series:
    """
    Risk-free return for each month (or quarter) ending on index[i]: annual yield ÷ 12 (÷ 4 for quarters),
    as in the template's Treasury-bill column. With a history, the yield known at the start of the
    period is used; dates outside the history use the nearest value.
    """
    if len(index) < 2:
        return pd.Series(dtype=float)
    idx = pd.DatetimeIndex(index)
    starts = idx[:-1]
    if rf_series is not None and len(rf_series):
        y = rf_series.reindex(rf_series.index.union(starts)).sort_index().ffill().bfill()
        annual = y.reindex(starts).values
    else:
        annual = np.full(len(starts), rf_const)
    return pd.Series(np.asarray(annual, dtype=float) / ppy, index=idx[1:])


def ann_mean(m: float, ppy: int) -> float:
    """Average period return → yearly figure by compounding: (1 + m) ^ periods per year − 1."""
    return (1 + m) ** ppy - 1 if pd.notna(m) else np.nan


def ratio_stats(r: pd.Series, rf: pd.Series, ppy: int) -> dict:
    """
    Template formulas on period returns r with risk-free rf (same index):
      Std Dev  = STDEV(r) × √ppy
      Sharpe   = ((1 + AVERAGE(r − rf)) ^ ppy − 1) ÷ (STDEV(r − rf) × √ppy)
      Sortino  = same top ÷ (√(Σ min(r − rf, 0)² ÷ N) × √ppy)       (N = all periods)
      Skewness = SKEW(r) ÷ √ppy,  Kurtosis = KURT(r) ÷ ppy            (excess kurtosis, scaled to a year)
    """
    rf = rf.reindex(r.index).fillna(0)
    ex = r - rf
    n = len(r)
    if n < 2:
        return {}
    std = r.std(ddof=1) * np.sqrt(ppy)
    ex_std = ex.std(ddof=1) * np.sqrt(ppy)
    top = ann_mean(ex.mean(), ppy)
    down = np.sqrt((np.minimum(ex, 0) ** 2).sum() / n) * np.sqrt(ppy)
    return {
        'ann_std': std,
        'sharpe': top / ex_std if ex_std > 0 else np.nan,
        'sortino': top / down if down > 0 else np.nan,
        'avg_period_ret': r.mean(),
        'worst_period': r.min(),
        'best_period': r.max(),
        'skew': r.skew() / np.sqrt(ppy) if n >= 3 else np.nan,
        'kurt': r.kurt() / ppy if n >= 4 else np.nan,
        'skew_raw': r.skew() if n >= 3 else np.nan,
        'kurt_raw': r.kurt() if n >= 4 else np.nan,
        'ex_ann': top,
        'n_periods': n,
    }


# ═════════════════════════════════════════════════════════════════════
# CORE METRICS
# ═════════════════════════════════════════════════════════════════════

def compute_metrics(nav: pd.Series, ann_factor: int, rf_const: float = 0.0,
                    rf_series: pd.Series | None = None) -> dict:
    """
    Performance metrics for one NAV series (template method, see ratio_stats):
      CAGR          = (End NAV ÷ Start NAV) ^ (365 ÷ days) − 1, from every NAV
      Annual Std Dev, Sharpe, Sortino, skew, kurtosis from MONTH-END returns
      Max Drawdown  from every NAV
    """
    nav = nav.dropna()
    nav = nav[nav > 0]
    if len(nav) < 3:
        return {}

    days = (nav.index[-1] - nav.index[0]).days
    if days <= 0:
        return {}
    years = days / YEAR_DAYS
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1 / years) - 1

    base, r, ppy = period_base(nav, ann_factor)
    if len(r) < 2:
        return {}
    rf = rf_simple(base.index, rf_const, rf_series, ppy)
    st = ratio_stats(r, rf, ppy)

    dd = nav / nav.cummax() - 1
    max_dd = dd.min()
    ann_std = st['ann_std']

    return {
        'start_date': nav.index[0],
        'end_date': nav.index[-1],
        'years': years,
        'cagr': cagr,
        'cv': ann_std / abs(cagr) if abs(cagr) > 1e-6 else np.nan,
        'rf_ann': ann_mean(rf.reindex(r.index).mean(), ppy),
        'max_dd': max_dd,
        'max_dd_date': dd.idxmin(),
        'calmar': cagr / abs(max_dd) if max_dd != 0 else np.nan,
        'n_obs': len(r),
        'ppy': ppy,
        **st,
    }


def since_inception_cagr(nav_full: pd.Series, end_date) -> float:
    """CAGR from the first NAV in the whole file to end_date."""
    nav = nav_full.dropna()
    nav = nav[(nav > 0) & (nav.index <= end_date)]
    if len(nav) < 2:
        return np.nan
    years = (nav.index[-1] - nav.index[0]).days / YEAR_DAYS
    if years <= 0:
        return np.nan
    return (nav.iloc[-1] / nav.iloc[0]) ** (1 / years) - 1


def benchmark_metrics(nav: pd.Series, bench: pd.Series, ann_factor: int,
                      rf_const: float = 0.0, rf_series: pd.Series | None = None) -> dict:
    """
    Benchmark-relative metrics on the dates where both series have values, from MONTH-END returns
    (quarter-end for quarterly data), following the team's template:
      Beta            = SLOPE(portfolio returns, benchmark returns)
      Tracking Error  = STDEV(r − b) × √12
      Information R.  = ((1 + AVERAGE(r − b)) ^ 12 − 1) ÷ Tracking Error
      Treynor         = ((1 + AVERAGE(r − rf)) ^ 12 − 1) ÷ Beta
      Jensen's Alpha  = regression of monthly excess returns (r − rf) on (b − rf), rf for EACH month;
                        the intercept (alpha per month) is annualised: (1 + alpha) ^ 12 − 1
      Capture         = Morningstar up / down capture on the same monthly returns
    """
    both = pd.concat([nav, bench], axis=1, keys=['p', 'b']).dropna()
    both = both[(both['p'] > 0) & (both['b'] > 0)]
    if len(both) < 6:
        return {}
    years = (both.index[-1] - both.index[0]).days / YEAR_DAYS
    if years <= 0:
        return {}
    cagr_p = (both['p'].iloc[-1] / both['p'].iloc[0]) ** (1 / years) - 1
    cagr_b = (both['b'].iloc[-1] / both['b'].iloc[0]) ** (1 / years) - 1

    base, ppy, _ = rolling_base(both['p'], ann_factor)
    base = both.loc[base.index] if ann_factor < 52 else both.resample('ME').last().dropna()
    rm = base.pct_change().dropna()
    if len(rm) < 3:
        return {}
    rf = rf_simple(base.index, rf_const, rf_series, ppy).reindex(rm.index).fillna(0)
    r, b = rm['p'], rm['b']

    var_b = b.var(ddof=1)
    beta = r.cov(b) / var_b if var_b > 0 else np.nan                      # = Excel SLOPE(r, b)
    ex_p, ex_b = r - rf, b - rf
    var_xb = ex_b.var(ddof=1)
    beta_x = ex_p.cov(ex_b) / var_xb if var_xb > 0 else np.nan
    alpha_m = ex_p.mean() - beta_x * ex_b.mean() if pd.notna(beta_x) else np.nan   # regression intercept
    alpha = ann_mean(alpha_m, ppy)

    active = r - b
    te = active.std(ddof=1) * np.sqrt(ppy)
    ir = ann_mean(active.mean(), ppy) / te if te > 0 else np.nan
    treynor = ann_mean(ex_p.mean(), ppy) / beta if pd.notna(beta) and beta != 0 else np.nan

    def _capture(mask):
        n = int(mask.sum())
        if n < 2:
            return np.nan
        gp = (1 + r[mask]).prod() ** (ppy / n) - 1
        gb = (1 + b[mask]).prod() ** (ppy / n) - 1
        return gp / gb if gb != 0 else np.nan

    return {
        'overlap_start': both.index[0],
        'overlap_end': both.index[-1],
        'bench_cagr': cagr_b,
        'excess': cagr_p - cagr_b,
        'beta': beta,
        'alpha': alpha,
        'treynor': treynor,
        'te': te,
        'ir': ir,
        'corr': r.corr(b),
        'up_capture': _capture(b > 0),
        'down_capture': _capture(b < 0),
    }


# ═════════════════════════════════════════════════════════════════════
# TRAILING RETURNS
# ═════════════════════════════════════════════════════════════════════

TRAILING = [('1M', 1), ('3M', 3), ('6M', 6), ('YTD', None), ('1Y', 12), ('3Y', 36), ('5Y', 60), ('Since Inception', 'SI')]


def trailing_returns(nav_full: pd.Series, end_date, tolerance_days: float = 7) -> dict:
    """
    Point-to-point returns ending at end_date.
    Periods longer than 1 year are annualised (CAGR). Returns NaN if history is too short.
    """
    nav = nav_full.dropna()
    nav = nav[(nav > 0) & (nav.index <= end_date)]
    out = {}
    if len(nav) < 2:
        return {k: np.nan for k, _ in TRAILING}

    end_val = nav.iloc[-1]
    end_dt = nav.index[-1]
    first_dt = nav.index[0]

    for label, months in TRAILING:
        if months == 'SI':
            yrs = (end_dt - first_dt).days / YEAR_DAYS
            tot = end_val / nav.iloc[0] - 1
            out[label] = (1 + tot) ** (1 / yrs) - 1 if yrs > 1 else tot
            continue
        if months is None:   # YTD
            target = pd.Timestamp(end_dt.year - 1, 12, 31)
        else:
            target = end_dt - pd.DateOffset(months=months)
        if target < first_dt - pd.Timedelta(days=tolerance_days):
            out[label] = np.nan
            continue
        start_val = nav.asof(target) if target >= first_dt else nav.iloc[0]
        if pd.isna(start_val) or start_val <= 0:
            out[label] = np.nan
            continue
        tot = end_val / start_val - 1
        yrs = (months or 0) / 12
        out[label] = (1 + tot) ** (1 / yrs) - 1 if yrs > 1 else tot
    return out


# ═════════════════════════════════════════════════════════════════════
# ROLLING
# ═════════════════════════════════════════════════════════════════════

def rolling_base(nav: pd.Series, ann_factor: int) -> tuple[pd.Series, int, int]:
    """
    Series used for rolling windows.
    Daily/weekly → month-end NAVs (12 per year, 1 obs per month).
    Monthly → as is. Quarterly → as is (4 per year, 1 obs per 3 months).
    Returns (series, periods_per_year, months_per_observation).
    """
    nav = nav.dropna()
    nav = nav[nav > 0]
    if ann_factor >= 52:
        return nav.resample('ME').last().dropna(), 12, 1
    if ann_factor == 4:
        return nav, 4, 3
    return nav, 12, 1


def rolling_metric(nav: pd.Series, window_months: int, metric: str, ann_factor: int,
                   rf_const: float = 0.0, rf_series: pd.Series | None = None) -> pd.Series:
    """Rolling 'std' (%), 'sharpe' or 'cagr' (%) over a window given in months."""
    base, ppy, months_per_obs = rolling_base(nav, ann_factor)
    w = max(2, int(round(window_months / months_per_obs)))
    if len(base) < w:
        return pd.Series(dtype=float)

    vals = base.values
    idx = base.index
    rets = base.pct_change().values
    rf_p = rf_simple(idx, rf_const, rf_series, ppy).values if metric == 'sharpe' else None

    out = {}
    for i in range(w - 1, len(base)):
        s, e = vals[i - w + 1], vals[i]
        years = (idx[i] - idx[i - w + 1]).days / YEAR_DAYS
        if years <= 0 or s <= 0:
            continue
        cagr = (e / s) ** (1 / years) - 1
        if metric == 'cagr':
            out[idx[i]] = cagr * 100
            continue
        r = rets[i - w + 2: i + 1]
        if len(r) < 2:
            continue
        sd = np.std(r, ddof=1) * np.sqrt(ppy)
        if metric == 'std':
            out[idx[i]] = sd * 100
        elif metric == 'sharpe':
            # template Sharpe inside the window: ((1 + avg excess) ^ ppy − 1) ÷ (std of excess × √ppy)
            ex = r - rf_p[i - w + 1: i]          # rf for the same periods as r
            ex_sd = np.std(ex, ddof=1) * np.sqrt(ppy)
            out[idx[i]] = ((1 + ex.mean()) ** ppy - 1) / ex_sd if ex_sd > 0 else np.nan
        else:
            raise ValueError(f"Unknown metric: {metric}")
    return pd.Series(out, dtype=float)


def period_returns(nav: pd.Series, ann_factor: int) -> pd.Series:
    """Monthly returns (%) for daily/weekly/monthly data, quarterly returns for quarterly data."""
    base, _, _ = rolling_base(nav, ann_factor)
    return base.pct_change().dropna() * 100


# ═════════════════════════════════════════════════════════════════════
# SAMPLE TEMPLATES
# ═════════════════════════════════════════════════════════════════════

def sample_nav_frame() -> pd.DataFrame:
    """Example NAV table in the expected layout (used by the template and the on-screen example)."""
    rng = np.random.default_rng(7)
    dates = pd.date_range('2019-01-31', periods=72, freq='ME')
    data = {'Date': dates.strftime('%d/%m/%Y')}
    for name, mu, sd in [('Portfolio A', 0.012, 0.05), ('Portfolio B', 0.010, 0.04),
                         ('Portfolio C', 0.009, 0.03), ('Nifty 50', 0.009, 0.045)]:
        r = rng.normal(mu, sd, len(dates))
        data[name] = np.round(100 * np.cumprod(1 + r), 2)
    return pd.DataFrame(data)


def sample_nav_workbook() -> bytes:
    """A small example Excel file showing the expected layout."""
    nav = sample_nav_frame()
    dates = pd.DatetimeIndex(pd.to_datetime(nav['Date'], format='%d/%m/%Y'))
    rf = pd.DataFrame({'Date': dates.strftime('%d/%m/%Y'),
                       'Risk-free yield (%)': np.round(np.linspace(6.6, 6.9, len(dates)), 2)})
    readme = pd.DataFrame({'How to use this file': [
        'Sheet "NAV": first column = Date, every other column = one portfolio (NAV or index level).',
        'Dates can be DD/MM/YYYY, YYYY-MM-DD or real Excel dates. Daily, weekly, monthly or quarterly data all work.',
        'A benchmark (e.g. Nifty 50) can be a column in the same sheet, or uploaded as a separate file.',
        'Sheet "RiskFree" (optional): Date + annual yield in percent, e.g. 91-day T-bill yields. Upload it under Risk-free rate.',
    ]})
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine='openpyxl') as w:
        nav.to_excel(w, sheet_name='NAV', index=False)
        rf.to_excel(w, sheet_name='RiskFree', index=False)
        readme.to_excel(w, sheet_name='ReadMe', index=False)
    return buf.getvalue()


# ═════════════════════════════════════════════════════════════════════
# ROBUSTNESS / SCENARIO ANALYSIS (same method as the original script)
# ═════════════════════════════════════════════════════════════════════

def scenario_analysis(fund_nav: pd.Series, bench_nav: pd.Series, ann_factor: int,
                      n_sims: int = 1000, seed: int = 42, step: float = 0.05,
                      horizon_months: int = 12) -> dict:
    """
    Bootstrap win:loss scenarios, following the Robustness of MSIP report:
      1. A 12-month holding period starts at every month-end (quarter-end for quarterly data):
         12-month return of fund and benchmark for each window (= 1-year CAGR).
      2. 'Win' windows = benchmark 12-month return > 0, 'loss' windows = benchmark return <= 0.
      3. For each win probability w in 0.00, 0.05, … 1.00 (plus the actual win probability): draw round(n·w) win periods and
         round(n·(1−w)) loss periods WITH replacement (fund and benchmark return from the
         same period stay together), keep the first n, and repeat n_sims times.
    Returns {'n', 'n_win', 'n_loss', 'actual_win', 'period', 'fund': {w: array}, 'bench': {w: array}, 'skipped': [w]}.
    """
    f_base, _, months_per_obs = rolling_base(fund_nav, ann_factor)
    b_base, _, _ = rolling_base(bench_nav, ann_factor)
    both = pd.concat([f_base, b_base], axis=1, keys=['f', 'b']).dropna(how='all')
    k = max(1, int(round(horizon_months / months_per_obs)))   # 12 month-ends (or 4 quarter-ends) apart
    rets = both.ffill().pct_change(periods=k).dropna()     # 12-month return of each window

    n = len(rets)
    out = {'n': n, 'period': f'{horizon_months}-month', 'horizon_months': horizon_months,
           'fund': {}, 'bench': {}, 'skipped': []}
    if n < 6:
        return out

    pos = rets[rets['b'] > 0].values     # win: benchmark 12-month return strictly above 0
    neg = rets[rets['b'] <= 0].values
    out.update(n_win=len(pos), n_loss=len(neg), actual_win=len(pos) / n,
               start=rets.index[0], end=rets.index[-1])

    rng = np.random.default_rng(seed)
    grid = [round(float(x), 2) for x in np.arange(0, 1 + 1e-9, step)]
    out['actual_key'] = round(len(pos) / n, 4)
    t = sorted(set(grid) | {out['actual_key']})
    for w in t:
        kp = int(np.round(n * w))
        kn = int(np.round(n * (1 - w)))
        if (kp > 0 and len(pos) == 0) or (kn > 0 and len(neg) == 0):
            out['skipped'].append(w)
            continue
        parts = []
        if kp:
            parts.append(pos[rng.integers(0, len(pos), size=(n_sims, kp))])
        if kn:
            parts.append(neg[rng.integers(0, len(neg), size=(n_sims, kn))])
        sample = np.concatenate(parts, axis=1)[:, :n, :]   # first n, like the original
        out['fund'][w] = sample[:, :, 0].ravel()
        out['bench'][w] = sample[:, :, 1].ravel()
    return out


def box_stats(values: np.ndarray) -> dict:
    """Box-plot numbers (Plotly's default rules: whiskers at the furthest point within 1.5×IQR)."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    iqr = q3 - q1
    lo_lim, hi_lim = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    inside = v[(v >= lo_lim) & (v <= hi_lim)]
    outl = np.unique(v[(v < lo_lim) | (v > hi_lim)])
    return {'q1': q1, 'median': med, 'q3': q3, 'mean': float(v.mean()),
            'lower': float(inside.min()) if inside.size else q1,
            'upper': float(inside.max()) if inside.size else q3,
            'outliers': outl, 'sd': float(v.std(ddof=1))}


# ═════════════════════════════════════════════════════════════════════
# VALUE AT RISK (historical)
# ═════════════════════════════════════════════════════════════════════

VAR_RULES = {'Daily': None, 'Weekly': 'W-FRI', 'Monthly': 'ME', 'Quarterly': 'QE'}
VAR_LABELS = {'Daily': '1 day', 'Weekly': '1 week', 'Monthly': '1 month', 'Quarterly': '1 quarter'}
MIN_VAR_OBS = 24


def var_periods_available(ann_factor: int) -> list:
    """VaR periods that make sense for the data frequency (default first)."""
    if ann_factor >= 252:
        return ['Monthly', 'Weekly', 'Daily']
    if ann_factor == 52:
        return ['Monthly', 'Weekly']
    if ann_factor == 12:
        return ['Monthly']
    return ['Quarterly']


def returns_for_period(nav: pd.Series, period: str) -> pd.Series:
    """Returns over each day / week (Friday close) / month-end / quarter-end."""
    nav = nav.dropna()
    nav = nav[nav > 0]
    rule = VAR_RULES[period]
    if rule:
        nav = nav.resample(rule).last().dropna()
    return nav.pct_change().dropna()


def historical_var(nav: pd.Series, period: str = 'Monthly', conf: float = 0.95) -> dict:
    """
    Historical VaR and CVaR (Expected Shortfall), shown as negative returns.
    VaR  = the (1 − conf) percentile of actual returns (linear interpolation,
           like Excel PERCENTILE.INC / pandas quantile).
    CVaR = average of all returns at or below the VaR.
    Needs at least MIN_VAR_OBS returns, otherwise NaN.
    """
    r = returns_for_period(nav, period)
    if len(r) < MIN_VAR_OBS:
        return {'var': np.nan, 'cvar': np.nan, 'n': len(r), 'n_tail': 0}
    var = float(r.quantile(1 - conf))
    tail = r[r <= var]
    return {'var': var, 'cvar': float(tail.mean()), 'n': len(r), 'n_tail': len(tail)}


# ═════════════════════════════════════════════════════════════════════
# MULTI-PERIOD VaR: historical (overlapping windows) + Monte Carlo
# (stationary block bootstrap with automatic block length)
# ═════════════════════════════════════════════════════════════════════

HORIZON_MONTHS = [1, 3, 6, 9, 12]


def _var_cvar(r: np.ndarray, conf: float) -> tuple[float, float]:
    """VaR = (1−conf) percentile (linear interpolation); CVaR = mean of values at or below it."""
    r = np.asarray(r, dtype=float)
    r = r[~np.isnan(r)]
    if r.size == 0:
        return np.nan, np.nan
    v = float(np.percentile(r, (1 - conf) * 100))
    return v, float(r[r <= v].mean())


def rolling_horizon_returns(nav: pd.Series, months: int) -> pd.Series:
    """
    Overlapping returns over `months`, starting on EVERY date in the data
    (every trading day for daily data). End value = last NAV on or before start + months.
    """
    nav = nav.dropna()
    nav = nav[nav > 0]
    if len(nav) < 3:
        return pd.Series(dtype=float)
    idx = nav.index
    targets = idx + pd.DateOffset(months=months)
    ok = targets <= idx[-1]
    if not ok.any():
        return pd.Series(dtype=float)
    end_pos = np.searchsorted(idx.values, targets[ok].values, side='right') - 1
    vals = nav.values
    start_vals = vals[:ok.sum()]
    return pd.Series(vals[end_pos] / start_vals - 1, index=idx[ok])


def historical_var_horizon(nav: pd.Series, months: int, conf: float, ann_factor: int) -> dict:
    """
    Historical VaR / CVaR for a 1–12 month holding period.
    1 month = separate calendar months (month-end NAVs).
    3+ months = overlapping windows starting on every date in the data.
    Rules: at least 36 windows (24 for 1 month) and history ≥ 5 × the period.
    """
    nav = nav.dropna()
    nav = nav[nav > 0]
    if len(nav) < 3:
        return {'var': np.nan, 'cvar': np.nan, 'windows': 0, 'separate': 0}
    hist_months = (nav.index[-1] - nav.index[0]).days / 30.4375
    if months == 1 and ann_factor >= 12:
        r = returns_for_period(nav, 'Monthly')
        if len(r) < MIN_VAR_OBS:
            return {'var': np.nan, 'cvar': np.nan, 'windows': len(r), 'separate': len(r)}
        v, c = _var_cvar(r.values, conf)
        return {'var': v, 'cvar': c, 'windows': len(r), 'separate': len(r)}
    r = rolling_horizon_returns(nav, months)
    separate = int(hist_months // months)
    if len(r) < 36 or hist_months < 5 * months:
        return {'var': np.nan, 'cvar': np.nan, 'windows': len(r), 'separate': separate}
    v, c = _var_cvar(r.values, conf)
    return {'var': v, 'cvar': c, 'windows': len(r), 'separate': separate}


def optimal_block_length(x: np.ndarray) -> float:
    """
    Politis & White (2004) automatic block length for the stationary bootstrap,
    with the Patton, Politis & White (2009) correction. Same steps as
    arch.bootstrap.optimal_block_length (stationary column), so results match that library.
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    nobs = len(x)
    if nobs < 10:
        return 1.0
    eps = x - x.mean()
    b_max = np.ceil(min(3 * np.sqrt(nobs), nobs / 3))
    kn = max(5, int(np.log10(nobs)))
    m_max = int(np.ceil(np.sqrt(nobs))) + kn
    cv = 2 * np.sqrt(np.log10(nobs) / nobs)       # band for an "insignificant" autocorrelation
    acv = np.zeros(m_max + 1)
    abs_acorr = np.zeros(m_max + 1)
    opt_m = None
    for i in range(m_max + 1):
        v1 = eps[i + 1:] @ eps[i + 1:]
        v2 = eps[:-(i + 1)] @ eps[:-(i + 1)]
        cross = eps[i:] @ eps[:nobs - i]
        acv[i] = cross / nobs
        abs_acorr[i] = abs(cross) / np.sqrt(v1 * v2) if v1 > 0 and v2 > 0 else 0.0
        if i >= kn and opt_m is None and np.all(abs_acorr[i - kn:i] < cv):
            opt_m = i - kn
    m = 2 * max(opt_m, 1) if opt_m is not None else m_max
    m = min(m, m_max)

    g, lr_acv = 0.0, acv[0]
    for k in range(1, m + 1):
        lam = 1.0 if k / m <= 0.5 else 2 * (1 - k / m)
        g += 2 * lam * k * acv[k]
        lr_acv += 2 * lam * acv[k]
    if lr_acv <= 0:
        return 1.0
    b_sb = ((2 * g ** 2) / (2 * lr_acv ** 2)) ** (1 / 3) * nobs ** (1 / 3)
    return float(min(b_sb, b_max))


def auto_block_months(monthly_returns: np.ndarray, lo: float = 1.0, hi: float = 12.0) -> float:
    """
    Average block length (in months) for the bootstrap. Uses the larger of the
    Politis–White length for returns and for squared returns, so both return memory
    and volatility clustering (bad months coming in groups) are kept. Limited to 1–12.
    """
    r = np.asarray(monthly_returns, dtype=float)
    r = r[~np.isnan(r)]
    b = max(optimal_block_length(r), optimal_block_length((r - r.mean()) ** 2))
    return float(np.clip(round(b, 1), lo, hi))


def stationary_bootstrap_paths(r: np.ndarray, length: int, avg_block: float,
                               n_paths: int = 10_000, seed: int = 42) -> np.ndarray:
    """
    Stationary bootstrap (Politis & Romano 1994): blocks of real consecutive returns with
    random lengths averaging `avg_block`; wraps around at the end of the history.
    Returns an (n_paths, length) array of returns.
    """
    r = np.asarray(r, dtype=float)
    n = len(r)
    rng = np.random.default_rng(seed)
    p = 1.0 / max(avg_block, 1.0)
    idx = np.empty((n_paths, length), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, n_paths)
    new_block = rng.random((n_paths, length)) < p
    fresh = rng.integers(0, n, (n_paths, length))
    for t in range(1, length):
        idx[:, t] = np.where(new_block[:, t], fresh[:, t], (idx[:, t - 1] + 1) % n)
    return r[idx]


def monte_carlo_var(nav: pd.Series, ann_factor: int, conf: float, block='auto',
                    horizons=HORIZON_MONTHS, n_paths: int = 10_000, seed: int = 42) -> dict:
    """
    Monte Carlo VaR / CVaR from 10,000 stationary-bootstrap paths of real monthly returns
    (quarterly returns for quarterly data). All horizons come from the same paths:
    the 3-month result uses the first 3 months of each 12-month path, and so on.
    """
    base, _, months_per_obs = rolling_base(nav, ann_factor)
    r = base.pct_change().dropna().values
    out = {'block': np.nan, 'n': len(r), 'res': {}}
    if len(r) < MIN_VAR_OBS:
        return out
    if block == 'auto':                       # Politis–White works in observations (months or quarters)
        blk_obs = auto_block_months(r, hi=12.0 / months_per_obs)
    else:
        blk_obs = max(float(block) / months_per_obs, 1.0)
    blk = blk_obs * months_per_obs            # report in months
    steps = int(np.ceil(max(horizons) / months_per_obs))
    paths = stationary_bootstrap_paths(r, steps, blk_obs, n_paths, seed)
    growth = np.cumprod(1 + paths, axis=1)
    out['samples'] = {}
    for h in horizons:
        k = h / months_per_obs
        if k < 1 or k != int(k):
            continue
        outcome = growth[:, int(k) - 1] - 1
        v, c = _var_cvar(outcome, conf)
        out['res'][h] = {'var': v, 'cvar': c, 'p_loss': float((outcome < 0).mean()),
                         'median': float(np.median(outcome))}
        out['samples'][h] = outcome.astype(np.float32)     # 10,000 simulated returns, for charts
    out['block'] = blk
    return out


# ═════════════════════════════════════════════════════════════════════
# FACTSHEET HELPERS
# ═════════════════════════════════════════════════════════════════════

def top_drawdowns(nav: pd.Series, n: int = 5) -> list:
    """
    Deepest peak-to-trough episodes (same rules as the Drawdown tab): an episode starts at a
    new high and runs to the next new high; its trough is the lowest point in between.
    """
    nav = nav.dropna()
    nav = nav[nav > 0]
    if len(nav) < 2:
        return []
    roll_max = nav.cummax()
    dd = nav / roll_max - 1
    group_id = (dd == 0).cumsum()
    out = []
    for _, grp in dd.groupby(group_id):
        if not (grp < 0).any():
            continue
        trough = grp.idxmin()
        peak = grp.index[0]
        after = nav.loc[trough:]
        rec = after[after >= roll_max.loc[peak]]
        out.append({
            'peak': peak, 'trough': trough, 'depth': float(grp.min()),
            'recovery': rec.index[0] if len(rec) else None,
            'days_to_recover': (rec.index[0] - trough).days if len(rec) else None,
        })
    out.sort(key=lambda e: e['depth'])
    return out[:n]


def trailing_stats(nav_full: pd.Series, end_date, ann_factor: int, tolerance_days: float = 7) -> dict:
    """
    For each trailing period (1M … 5Y, YTD, Since Inception) ending at end_date:
      'ret' — return (annualised for periods over 1 year, as in trailing_returns)
      'mdd' — maximum drawdown inside that period
      'vol' — annualised volatility of the returns inside that period (needs 3+ returns)
    """
    nav = nav_full.dropna()
    nav = nav[(nav > 0) & (nav.index <= end_date)]
    rets = trailing_returns(nav_full, end_date, tolerance_days)
    out = {}
    if len(nav) < 2:
        return {k: {'ret': np.nan, 'mdd': np.nan, 'vol': np.nan} for k, _ in TRAILING}
    end_dt, first_dt = nav.index[-1], nav.index[0]
    for label, months in TRAILING:
        r = rets.get(label, np.nan)
        if months == 'SI':
            start = first_dt
        elif months is None:
            start = pd.Timestamp(end_dt.year - 1, 12, 31)
        else:
            start = end_dt - pd.DateOffset(months=months)
        if pd.isna(r):
            out[label] = {'ret': np.nan, 'mdd': np.nan, 'vol': np.nan}
            continue
        # window = last NAV on/before the start date through the end
        sub = nav[nav.index >= (nav.index[nav.index <= start][-1] if (nav.index <= start).any() else first_dt)]
        mdd = float((sub / sub.cummax() - 1).min()) if len(sub) > 1 else np.nan
        pr = sub.pct_change().dropna()
        vol = float(pr.std(ddof=1) * np.sqrt(ann_factor)) if len(pr) >= 3 else np.nan
        out[label] = {'ret': r, 'mdd': mdd, 'vol': vol}
    return out


def benchmark_drawdown_comparison(bench: pd.Series, portfolios: dict, n: int = 5) -> list:
    """
    The benchmark's n deepest drawdown episodes and how each portfolio did in the same windows.
    For each episode (benchmark peak → benchmark trough):
      bench: fall (trough ÷ peak − 1) and days to recover (trough → benchmark back at its peak level)
      each portfolio: return over the same peak → trough dates, and days to recover
      (from the benchmark's trough date until the portfolio is back at its own NAV on the peak date;
       0 if it was already there). None = not recovered yet; NaN = no data for that window.
    """
    episodes = top_drawdowns(bench, n)
    out = []
    for e in episodes:
        b_days = e['days_to_recover']
        row = {'peak': e['peak'], 'trough': e['trough'], 'bench_fall': e['depth'],
               'bench_days': b_days, 'ports': {}}
        for name, nav in portfolios.items():
            s = nav.dropna()
            s = s[s > 0]
            if s.empty or s.index[0] > e['peak'] or s.index[-1] < e['trough']:
                row['ports'][name] = {'fall': np.nan, 'days': np.nan}
                continue
            start_val = s.asof(e['peak'])
            trough_val = s.asof(e['trough'])
            fall = trough_val / start_val - 1
            if trough_val >= start_val:
                days = 0
            else:
                after = s.loc[e['trough']:]
                rec = after[after >= start_val]
                days = (rec.index[0] - e['trough']).days if len(rec) else None
            row['ports'][name] = {'fall': float(fall), 'days': days}
        out.append(row)
    return out


# ═════════════════════════════════════════════════════════════════════
# RETURN-TARGET PROBABILITIES (rolling 12-month returns)
# ═════════════════════════════════════════════════════════════════════

def target_outcomes(nav: pd.Series, bench: pd.Series | None, ann_factor: int, months: int = 12,
                    n_paths: int = 10_000, seed: int = 42) -> dict:
    """
    12-month returns of the portfolio (and the benchmark over the SAME periods), two ways:

    Historical — rolling windows starting on every date in the data (every trading day for daily files);
                 end value = last NAV on or before start + 12 months. Portfolio and benchmark windows are
                 matched on the same start date.
    Monte Carlo — 10,000 paths of 12 months built by a stationary block bootstrap of REAL monthly returns;
                  each simulated month takes the portfolio AND benchmark return from the same real month,
                  so their link is kept. Block length: Politis–White on both series (larger one, 1–12 months).

    Returns {'hist_p', 'hist_b', 'hist_windows', 'hist_separate', 'mc_p', 'mc_b', 'mc_block', 'mc_n'}.
    """
    out = {'hist_p': np.array([]), 'hist_b': None, 'hist_windows': 0, 'hist_separate': 0,
           'mc_p': np.array([]), 'mc_b': None, 'mc_block': np.nan, 'mc_n': 0}
    nav = nav.dropna()
    nav = nav[nav > 0]
    if len(nav) < 3:
        return out

    # ── Historical rolling windows ──
    hp = rolling_horizon_returns(nav, months)
    if bench is not None:
        b = bench.dropna()
        b = b[b > 0]
        hb = rolling_horizon_returns(b, months)
        both = pd.concat([hp, hb], axis=1, keys=['p', 'b']).dropna()
        out['hist_p'], out['hist_b'] = both['p'].values, both['b'].values
    else:
        out['hist_p'] = hp.values
    out['hist_windows'] = len(out['hist_p'])
    out['hist_separate'] = int(((nav.index[-1] - nav.index[0]).days / 30.4375) // months)

    # ── Monte Carlo (paired block bootstrap of monthly returns) ──
    f_base, _, months_per_obs = rolling_base(nav, ann_factor)
    if bench is not None:
        b_base, _, _ = rolling_base(bench, ann_factor)
        base = pd.concat([f_base, b_base], axis=1, keys=['p', 'b']).dropna()
    else:
        base = f_base.to_frame('p')
    r = base.pct_change().dropna().values                     # (n, 1 or 2)
    out['mc_n'] = len(r)
    if len(r) < MIN_VAR_OBS:
        return out
    hi = 12.0 / months_per_obs
    blk_obs = max(auto_block_months(r[:, j], hi=hi) for j in range(r.shape[1]))
    steps = int(round(months / months_per_obs))
    paths = stationary_bootstrap_paths(r, steps, blk_obs, n_paths, seed)   # (paths, steps, cols)
    growth = np.prod(1 + paths, axis=1) - 1                                # (paths, cols)
    out['mc_p'] = growth[:, 0]
    out['mc_b'] = growth[:, 1] if r.shape[1] > 1 else None
    out['mc_block'] = blk_obs * months_per_obs
    return out


def target_probabilities(o: dict, ret_target: float, excess_target: float, min_hist: int = 12) -> dict:
    """
    From target_outcomes(): for 'hist' and 'mc'
      p_ret    — share of 12-month periods with portfolio return > ret_target
      p_excess — share with (portfolio − benchmark) return > excess_target
      avg_ret_when_excess — average portfolio return in the periods where excess > excess_target
      n_excess — how many periods that average is based on
    """
    res = {}
    for m, p, b, need in (('hist', o['hist_p'], o['hist_b'], min_hist), ('mc', o['mc_p'], o['mc_b'], 1)):
        r = {'p_ret': np.nan, 'p_excess': np.nan, 'avg_ret_when_excess': np.nan, 'n_excess': 0}
        if p is not None and len(p) >= need:
            r['p_ret'] = float((p > ret_target).mean())
            if b is not None and len(b) == len(p):
                ex = p - b
                hit = ex > excess_target
                r['p_excess'] = float(hit.mean())
                r['n_excess'] = int(hit.sum())
                r['avg_ret_when_excess'] = float(p[hit].mean()) if hit.any() else np.nan
        res[m] = r
    return res
