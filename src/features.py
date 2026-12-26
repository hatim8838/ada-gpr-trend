# Written with the help of Claude (Anthropic), used as a coding assistant to write: trend signal, prediction target, explanatory variables.
"""Trend signal, prediction target and explanatory variables.

Used by notebooks/03_features.ipynb (to build the table) and by the modelling
notebooks (for the lists of variables).
"""
import numpy as np
import pandas as pd

ASSETS = ["wti", "brent", "gold"]

# Variables available without the geopolitical risk index.
BASE_FEATURES = [
    "signal",          # +1 long, -1 short (trend rule)
    "mom_1", "mom_4", "mom_12", "mom_26",
    "vol_12",
    "trend_strength",
    "log_vix", "d_vix",
    "ret_eurusd", "d_yield_10y",
]

# Variables built from the AI-GPR index.
GPR_FEATURES = [
    "log_gpr_ai", "gpr_ai_shock",
    "log_gpr_oil", "gpr_oil_shock",
    "gpr_oil_nregions",
    "gpr_threats_share",
    "signal_x_gpr_ai_shock", "signal_x_gpr_oil_shock",
]


def past_return(price, weeks):
    """Return over the last `weeks` weeks, known at the close of the current week."""
    return price / price.shift(weeks) - 1


def trend_signal(price, lookback=12):
    """Trend rule: long (+1) if the price rose over the lookback, short (-1) otherwise."""
    mom = past_return(price, lookback)
    return pd.Series(np.where(mom > 0, 1.0, -1.0), index=price.index).where(mom.notna())


def shock(series, window=12, log1p=False):
    """Log deviation of this week's value from its average over the previous `window` weeks."""
    f = np.log1p if log1p else np.log
    past_mean = series.shift(1).rolling(window).mean()
    return f(series) - f(past_mean)


def common_features(weekly):
    """Variables that are the same for every asset (market controls and AI-GPR)."""
    out = pd.DataFrame(index=weekly.index)
    out["log_vix"] = np.log(weekly["vix"])
    out["d_vix"] = weekly["vix"].diff()
    out["ret_eurusd"] = weekly["eurusd"].pct_change(fill_method=None)
    out["d_yield_10y"] = weekly["yield_10y"].diff()

    out["log_gpr_ai"] = np.log(weekly["gpr_ai"])
    out["gpr_ai_shock"] = shock(weekly["gpr_ai"])
    out["log_gpr_oil"] = np.log1p(weekly["gpr_oil"])  # the oil index can be 0
    out["gpr_oil_shock"] = shock(weekly["gpr_oil"], log1p=True)
    out["gpr_oil_nregions"] = weekly["gpr_oil_nregions"]
    out["gpr_threats_share"] = weekly["gpr_threats"] / (weekly["gpr_threats"] + weekly["gpr_acts"])
    return out


def asset_table(weekly, asset, lookback=12):
    """One row per week for one asset: signal, target, and all variables."""
    price = weekly[asset]
    ret = weekly[f"ret_{asset}"]

    out = common_features(weekly)
    out.insert(0, "asset", asset)
    out["signal"] = trend_signal(price, lookback)
    for w in (1, 4, 12, 26):
        out[f"mom_{w}"] = past_return(price, w)
    out["vol_12"] = ret.rolling(12).std()
    out["trend_strength"] = out["mom_12"].abs() / (out["vol_12"] * np.sqrt(12))
    out["signal_x_gpr_ai_shock"] = out["signal"] * out["gpr_ai_shock"]
    out["signal_x_gpr_oil_shock"] = out["signal"] * out["gpr_oil_shock"]

    # Target: does the trend position earn a positive return next week?
    out["ret_next"] = ret.shift(-1)
    out["trend_ret_next"] = out["signal"] * out["ret_next"]
    out["target"] = (out["trend_ret_next"] > 0).astype(float).where(out["trend_ret_next"].notna())
    return out


def build_panel(weekly, assets=ASSETS, lookback=12):
    """Stack the asset tables and drop weeks where any variable or the target is missing."""
    panel = pd.concat([asset_table(weekly, a, lookback) for a in assets])
    panel.index.name = "week_end"
    needed = BASE_FEATURES + GPR_FEATURES + ["ret_next", "target"]
    return panel.dropna(subset=needed).reset_index()
