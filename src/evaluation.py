# Written with the help of Claude (Anthropic), used as a coding assistant to write: strategy returns, performance measures, test on return differences.
"""Performance measures for weekly strategy returns."""
import numpy as np
import pandas as pd

WEEKS_PER_YEAR = 52


def max_drawdown(returns):
    """Largest fall from a previous peak of the cumulative value (a negative number)."""
    value = (1 + returns.fillna(0)).cumprod()
    return (value / value.cummax() - 1).min()


def performance(returns):
    """Annualised return, volatility, Sharpe ratio (no risk-free rate), max drawdown, hit rate."""
    r = returns.dropna()
    ann_ret = r.mean() * WEEKS_PER_YEAR
    ann_vol = r.std() * np.sqrt(WEEKS_PER_YEAR)
    return pd.Series({
        "ann_return": ann_ret,
        "ann_volatility": ann_vol,
        "sharpe": ann_ret / ann_vol if ann_vol > 0 else np.nan,
        "max_drawdown": max_drawdown(r),
        "hit_rate": (r > 0).mean(),
        "weeks": len(r),
    })


def strategy_returns(signal, p, ret_next, cost=0.0005, threshold=0.5):
    """Weekly returns of a strategy that holds the trend position only when p > threshold.

    signal: +1 / -1 trend position; p: predicted probability that the position pays off;
    ret_next: the asset's return over the following week. Position is signal or 0.
    A cost of `cost` (default 5 basis points) is paid on every unit of position change.
    All three inputs must be indexed by week, for a single asset.
    """
    position = np.where(p > threshold, signal, 0.0)
    position = pd.Series(position, index=signal.index)
    turnover = position.diff().abs().fillna(position.abs())
    return position * ret_next - cost * turnover


def mean_difference_test(a, b, lags=4):
    """Mean of (b - a) weekly returns with a Newey-West t-test (positive = b earns more)."""
    import statsmodels.api as sm

    d = (pd.Series(b) - pd.Series(a)).dropna().to_numpy()
    res = sm.OLS(d, np.ones_like(d)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return pd.Series({"ann_mean_diff": res.params[0] * WEEKS_PER_YEAR, "t_stat": res.tvalues[0],
                      "p_value": res.pvalues[0]})
