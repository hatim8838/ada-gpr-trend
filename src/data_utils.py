# Written with the help of Claude (Anthropic), used as a coding assistant to write: loading, cleaning and download functions, detection of gold futures roll days.
"""Shared helpers for loading and cleaning the raw data.

Used by notebooks/01_get_data.ipynb and notebooks/02_clean.ipynb.
"""
from pathlib import Path

import numpy as np
import pandas as pd

# Raw files: name -> (date column, value column).
RAW_FILES = {
    "ai_gpr_daily": ("Date", None),  # None = keep all columns
    "wti_spot": ("date", "wti_spot"),
    "brent_spot": ("date", "brent_spot"),
    "wti_fut": ("Date", "Close"),
    "brent_fut": ("Date", "Close"),
    "gold_fut": ("Date", None),  # Close and Volume, Volume is needed to find rolls
    "vix": ("Date", "Close"),
    "eurusd": ("date", "eurusd"),
    "yield_10y": ("date", "yield_10y"),
    "real_yield_10y": ("date", "real_yield_10y"),
}

# Regional oil sub-indices of the AI-GPR file.
GPR_REGIONS = [
    "GPR_OIL_MiddleEast", "GPR_OIL_Russia", "GPR_OIL_USA", "GPR_OIL_Venezuela",
    "GPR_OIL_Africa", "GPR_OIL_Americas", "GPR_OIL_Asia", "GPR_OIL_NorthSea",
]


def load_raw(name, raw_dir):
    """Read one raw CSV, parse dates, sort, and return a DataFrame or Series."""
    date_col, value_col = RAW_FILES[name]
    df = pd.read_csv(Path(raw_dir) / f"{name}.csv", parse_dates=[date_col])
    df = df.rename(columns={date_col: "date"}).set_index("date").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    if value_col is not None:
        return df[value_col].rename(name)
    return df


def drop_weekend_rows(obj):
    """Remove Saturday/Sunday rows (Yahoo sometimes adds a partial Sunday bar)."""
    return obj[obj.index.dayofweek < 5]


def summarise(obj, name):
    """One row of the inventory table: period, rows, missing values, non-positive values."""
    s = obj if isinstance(obj, pd.Series) else obj.iloc[:, 0]
    return {
        "file": name,
        "first": s.index.min().date(),
        "last": s.index.max().date(),
        "rows": len(s),
        "missing": int(s.isna().sum()),
        "non_positive": int((s <= 0).sum()),
        "weekend_rows": int((s.index.dayofweek >= 5).sum()),
    }


def find_roll_days(fut, last_n_days=8):
    """Find the days a Yahoo continuous futures series switches to the next contract.

    Pattern seen in gold_fut.csv (e.g. Jan 2024, Mar 2024): on the old contract's
    last day in the series the volume collapses, and on the next day it jumps back up
    (the new front contract). The roll day is that next day; its return mixes two
    contracts and is not a market move.

    Rule: in each month before a delivery month, among its last `last_n_days`
    business days, the roll day is the day with the largest rise in log volume.
    If the volume is missing or zero in that window (mostly 2000-2007), we fall back
    to a calendar rule: the second-to-last business day of that month.

    fut: DataFrame with columns Close and Volume, indexed by date.
    Returns a sorted DatetimeIndex of roll days (one per pre-delivery month).
    """
    log_vol = np.log(fut["Volume"].replace(0, np.nan))
    jump = log_vol.diff()
    rolls = []
    for period, days in fut.groupby(fut.index.to_period("M")).groups.items():
        if not _is_pre_delivery_month(period.month):
            continue
        days = pd.DatetimeIndex(sorted(days))
        if len(days) < 2:
            continue
        window = jump.loc[days[-last_n_days:]]
        if window.notna().all():
            rolls.append(window.idxmax())
        else:
            rolls.append(days[-2])
    return pd.DatetimeIndex(rolls).sort_values()


def _is_pre_delivery_month(month):
    # COMEX gold (GC) active delivery months: Feb, Apr, Jun, Aug, Oct, Dec.
    # The roll happens near the end of the month before: Jan, Mar, May, Jul, Sep, Nov.
    return month in (1, 3, 5, 7, 9, 11)


def daily_returns_without_rolls(close, roll_days):
    """Simple daily returns with the roll-day returns set to 0 (that day is dropped)."""
    r = close.pct_change(fill_method=None)
    r.loc[r.index.isin(roll_days)] = 0.0
    return r


def weekly_last(s, rule="W-FRI"):
    """Last available value of each week ending Friday (holiday Fridays use Thursday)."""
    return s.dropna().resample(rule).last()


def weekly_compound(daily_r, rule="W-FRI"):
    """Compound daily returns into weekly returns (weeks ending Friday)."""
    return (1 + daily_r.fillna(0)).resample(rule).prod() - 1


# ---------------------------------------------------------------------------
# Download (used by 01_get_data). Files already in data/raw are kept unless
# overwrite=True, so the analysis runs on the same snapshot every time.
# ---------------------------------------------------------------------------

# file name -> FRED series id
FRED_SERIES = {
    "wti_spot": "DCOILWTICO",
    "brent_spot": "DCOILBRENTEU",
    "eurusd": "DEXUSEU",
    "yield_10y": "DGS10",
    "real_yield_10y": "DFII10",
}

# file name -> (Yahoo ticker, columns kept)
YAHOO_SERIES = {
    "wti_fut": ("CL=F", ["Close", "Volume"]),
    "brent_fut": ("BZ=F", ["Close", "Volume"]),
    "gold_fut": ("GC=F", ["Close", "Volume"]),
    "vix": ("^VIX", ["Close"]),
}


def download_fred(name, raw_dir, end, overwrite=False):
    """Download one FRED series as CSV (columns: date, <name>). Missing days stay empty."""
    path = Path(raw_dir) / f"{name}.csv"
    if path.exists() and not overwrite:
        return f"{name}: kept existing file"
    series_id = FRED_SERIES[name]
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    df = pd.read_csv(url, na_values=".")
    df.columns = ["date", name]
    df = df[pd.to_datetime(df["date"]) <= pd.Timestamp(end)]
    df.to_csv(path, index=False)
    return f"{name}: downloaded {series_id} from FRED ({len(df)} rows)"


def download_yahoo(name, raw_dir, start, end, overwrite=False):
    """Download one Yahoo Finance series (columns: Date, Close[, Volume])."""
    path = Path(raw_dir) / f"{name}.csv"
    if path.exists() and not overwrite:
        return f"{name}: kept existing file"
    import yfinance as yf  # only needed when something is actually downloaded

    ticker, cols = YAHOO_SERIES[name]
    df = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=False)[cols]
    df.index = df.index.tz_localize(None).normalize()
    df.index.name = "Date"
    df.to_csv(path)
    return f"{name}: downloaded {ticker} from Yahoo Finance ({len(df)} rows)"
