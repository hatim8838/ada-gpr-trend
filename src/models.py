# Written with the help of Claude (Anthropic), used as a coding assistant to write: models, walk-forward validation, Diebold-Mariano test.
"""Models and walk-forward validation used by notebooks/04_models.ipynb."""
import warnings

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 0

# scikit-learn 1.10 renames C to alpha = 1 / C; C still works and is kept so the
# code runs on older versions too.
warnings.filterwarnings("ignore", message=".*'C' was deprecated.*", category=FutureWarning)
ASSET_DUMMIES = ["asset_brent", "asset_gold"]  # WTI is the reference asset


def add_asset_dummies(panel):
    """One column per asset (except WTI), so a pooled model can have asset-specific intercepts."""
    out = panel.copy()
    out["asset_brent"] = (out["asset"] == "brent").astype(float)
    out["asset_gold"] = (out["asset"] == "gold").astype(float)
    return out.sort_values(["week_end", "asset"]).reset_index(drop=True)


def make_constant():
    """Benchmark without any variable: always predicts the training-window share of target = 1."""
    return GridSearchCV(DummyClassifier(), {"strategy": ["prior"]}, cv=TimeSeriesSplit(n_splits=5),
                        scoring="neg_log_loss")


def make_logit():
    """L2-regularised logistic regression on standardised variables.

    The penalty strength C is chosen inside each training window by k-fold
    cross-validation on the log-loss. The folds are taken in time order
    (TimeSeriesSplit) instead of shuffled, so that a model is never validated on
    weeks that come before the weeks it was trained on.
    """
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    grid = {"logisticregression__C": [0.0001, 0.001, 0.01, 0.1, 1.0]}
    return GridSearchCV(pipe, grid, cv=TimeSeriesSplit(n_splits=5), scoring="neg_log_loss")


def make_adaboost():
    """AdaBoost over shallow decision trees grown with the entropy criterion.

    Each weak learner is a tree of depth 1 or 2 with at least 100 observations per
    leaf, and the learning rate is low: the signal in weekly returns is weak, and a
    flexible model overfits easily. The number of trees and their depth are chosen
    inside each training window by time-ordered cross-validation on the log-loss.
    """
    tree = DecisionTreeClassifier(criterion="entropy", min_samples_leaf=100, random_state=SEED)
    model = AdaBoostClassifier(estimator=tree, learning_rate=0.1, random_state=SEED)
    grid = {"estimator__max_depth": [1, 2], "n_estimators": [50, 200]}
    return GridSearchCV(model, grid, cv=TimeSeriesSplit(n_splits=5), scoring="neg_log_loss", n_jobs=-1)


def walk_forward(panel, features, make_model, first_test_year=2008, last_test_year=2026):
    """Train on all years before Y, predict year Y, for every Y in the test range.

    A week's target uses the return of the following week, so training weeks whose
    target would reach into year Y are left out of the training set.

    Returns one row per test observation (week_end, asset, target, p) and the
    hyperparameters chosen each year.
    """
    preds, chosen = [], []
    for year in range(first_test_year, last_test_year + 1):
        start = pd.Timestamp(f"{year}-01-01")
        train = panel[panel["week_end"] + pd.Timedelta(days=7) < start]
        test = panel[panel["week_end"].dt.year == year]
        if test.empty:
            continue
        model = make_model().fit(train[features], train["target"])
        out = test[["week_end", "asset", "target", "signal", "trend_ret_next"]].copy()
        out["p"] = model.predict_proba(test[features])[:, 1]
        preds.append(out)
        chosen.append({"year": year, **model.best_params_})
    return pd.concat(preds, ignore_index=True), pd.DataFrame(chosen)


def log_loss_by_row(y, p, eps=1e-12):
    """Log-loss of each prediction (lower is better)."""
    p = np.clip(p, eps, 1 - eps)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def diebold_mariano(loss_a, loss_b, lags=4):
    """Test whether model b has a lower average loss than model a.

    Regresses the loss difference (a - b) on a constant with Newey-West standard
    errors, which allow for autocorrelation over `lags` weeks. Returns the mean
    difference (positive = b is better), its t-statistic and the two-sided p-value.
    """
    import statsmodels.api as sm

    d = np.asarray(loss_a) - np.asarray(loss_b)
    res = sm.OLS(d, np.ones_like(d)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return pd.Series({"mean_diff": res.params[0], "t_stat": res.tvalues[0], "p_value": res.pvalues[0]})
