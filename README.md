# Geopolitical risk and trend-following on oil and gold

Does a daily geopolitical risk index (AI-GPR) help predict whether a trend-following position on oil and gold earns a positive return the following week? We compare a logistic regression with and without the index, and AdaBoost over decision trees, against the trend rule alone.

ADA semester project, HEC Lausanne, autumn 2026. Author: Hatim Dekkak.

- Paper: `paper.pdf`
- Recording (about 15 minutes): `recording.mp4`

## Main result

At the weekly horizon, the AI-GPR index does not help. Adding it to a logistic regression makes the out-of-sample forecasts worse (Diebold-Mariano p ≈ 0.04, but 0.35 when ten Brent weeks with missing prices are treated differently), and the strategy built on them earns 5 % a year less (p ≈ 0.003). AdaBoost over decision trees does significantly worse than the logistic regression, with or without the index. The best strategy, a trend rule filtered by a logistic regression without the index, reaches a Sharpe ratio of 0.49 over 2008-2026, against 0.12 for the trend rule alone; that gain is not statistically significant.

## Install

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run, in this order

Run each notebook from a fresh kernel (Restart and Run All). Each one reads what the previous one saved.

| Notebook | What it does | Produces |
|---|---|---|
| `notebooks/01_get_data.ipynb` | Downloads missing raw files, checks them, measures AI-GPR revisions, shows futures roll jumps | `figures/gpr_regions_zero_share.png` |
| `notebooks/02_clean.ipynb` | Spot oil prices, gold futures without roll-day returns, one-day lag on AI-GPR, weekly table | `data/processed/weekly.csv`, `data/processed/gold_roll_days.csv`, `figures/gold_roll_adjustment.png` |
| `notebooks/03_features.ipynb` | 12-week trend signal, target (does the trend position earn a positive return next week?), explanatory variables with and without AI-GPR, baseline performance of the trend rule | `data/processed/features.csv`, `figures/trend_rule_cumulative.png`, `figures/gpr_level_and_shock.png`, `figures/feature_correlations.png` |
| `notebooks/04_models.ipynb` | In-sample logistic regression per asset; walk-forward validation 2008-2026 of a constant benchmark, logistic regression and AdaBoost over entropy decision trees, each without and with AI-GPR; accuracy, precision, recall, F1, log-loss and confusion matrices; Diebold-Mariano tests; partial dependence; calibration | `data/processed/predictions.csv`, `tables/oos_scores_*.csv`, `tables/diebold_mariano.csv`, `tables/insample_logit_coefficients.csv`, `figures/partial_dependence_adaboost.png`, `figures/calibration.png` |
| `notebooks/05_backtest_figures.ipynb` | Strategies built on the predictions, with transaction costs; returns, Sharpe ratio and maximum drawdown; crisis episodes and high-risk weeks; robustness; all tables of the paper in CSV and LaTeX | `tables/*.csv`, `tables/*.tex`, `figures/backtest_cumulative_drawdown.png`, `figures/sharpe_high_risk_weeks.png` |

Functions used by more than one notebook are in `src/`: `data_utils.py` (loading and cleaning), `features.py` (signal, target, variables), `models.py` (models and walk-forward validation), `evaluation.py` (strategy returns and performance measures) and `plotting.py` (common style of the figures, saved as vector PDF for the paper and as PNG). Random seeds are fixed, so every run gives the same numbers. scikit-learn 1.6 or later is needed: older versions use another variant of AdaBoost by default.

**Running time and resources.** All notebooks run in the Nuvolos workspace; no other resource is needed. The five notebooks take about 10 minutes together on a single core; `04_models` takes almost all of it (AdaBoost's grid search, which uses all available cores when there are several).

## Data

| File | Source | Series | Licence / terms |
|---|---|---|---|
| `ai_gpr_daily.csv` | Iacoviello and Tong (2026), AI-GPR index, matteoiacoviello.com/ai_gpr.html | daily index and sub-indices | provided by the authors for research use; cite Iacoviello and Tong (2026) |
| `wti_spot.csv`, `brent_spot.csv` | FRED, from the U.S. EIA | DCOILWTICO, DCOILBRENTEU | public domain (EIA) |
| `eurusd.csv` | FRED, from the Federal Reserve H.10 | DEXUSEU | public domain |
| `yield_10y.csv`, `real_yield_10y.csv` | FRED, from the U.S. Treasury | DGS10, DFII10 | public domain |
| `wti_fut.csv`, `brent_fut.csv`, `gold_fut.csv`, `vix.csv` | Yahoo Finance via `yfinance` | CL=F, BZ=F, GC=F, ^VIX | Yahoo terms of use; download code in `01_get_data` |

Snapshot downloaded in autumn 2026; the common sample is 8 September 2000 to 25 September 2026 (1 360 weeks). Cleaning steps are described in `02_clean.ipynb` and in section 4 of the paper.

## Use of AI tools and code not written by the author

Declared in the appendix of the paper.
