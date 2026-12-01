"""Part C task 3 (7 marks): collinearity and a spend model with Ridge and Lasso.

(a) correlation matrix of the four viewing features, pairs with |r| > 0.9
(b) churned == 0 only: predict next_cycle_recharge_inr; LinearRegression, Ridge, Lasso(max_iter=10000),
    alpha by GridSearchCV(cv=5, scoring="r2") over {0.001, ..., 100}; report alpha, CV R2, test R2/MAE/RMSE
(c) coefficients Lasso sets to exactly zero
(d) stability: five 80% subsamples, population std (ddof=0) of the hours_watched_per_week coefficient
fit_spend_models() is reused by revenue_at_risk.py.
Run:    python -m part_c.spend_model
"""
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import RANDOM_STATE
from part_c.cluster import load_subscribers

VIEWING = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
SPEND_FEATURES = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week",
                  "sports_hours_per_week", "channels_watched", "support_calls_90d"]
TARGET = "next_cycle_recharge_inr"
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]


def spend_split():
    """Retained subscribers (churned == 0) only, 80/20 split: X_train, X_test, y_train, y_test."""
    kept = load_subscribers().query("churned == 0")
    return train_test_split(kept[SPEND_FEATURES], kept[TARGET], test_size=0.2, random_state=RANDOM_STATE)


def pipe(model):
    return Pipeline([("scale", StandardScaler()), ("model", model)])


def fit_spend_models(X_train, y_train):
    """Fit LinearRegression, and Ridge / Lasso with alpha chosen by 5-fold CV R2 on the training rows.

    Returns {"linear": (pipeline, cv_r2), "ridge": (pipeline, cv_r2), "lasso": (pipeline, cv_r2)}.
    """
    out = {}
    linear = pipe(LinearRegression())
    out["linear"] = (linear.fit(X_train, y_train), cross_val_score(linear, X_train, y_train, cv=5, scoring="r2").mean())
    for name, model in (("ridge", Ridge()), ("lasso", Lasso(max_iter=10000))):
        search = GridSearchCV(pipe(model), {"model__alpha": ALPHAS}, cv=5, scoring="r2").fit(X_train, y_train)
        out[name] = (search.best_estimator_, search.best_score_)
    return out


def main():
    subs = load_subscribers()
    corr = subs[VIEWING].corr()
    print("== (a) correlation matrix\n" + corr.round(3).to_string())
    print("pairs with |r| > 0.9:")
    for a, b in combinations(VIEWING, 2):
        if abs(corr.loc[a, b]) > 0.9:
            print(f"  {a} - {b}: {corr.loc[a, b]:.3f}")

    X_train, X_test, y_train, y_test = spend_split()
    print(f"\n== (b) retained subscribers: train {len(X_train)}, test {len(X_test)}")
    models = fit_spend_models(X_train, y_train)
    rows = []
    for name, (model, cv_r2) in models.items():
        pred = model.predict(X_test)
        alpha = model.named_steps["model"].alpha if name != "linear" else None
        rows.append({"model": name, "best_alpha": alpha, "cv_r2": cv_r2, "test_r2": r2_score(y_test, pred),
                     "test_mae": mean_absolute_error(y_test, pred),
                     "test_rmse": mean_squared_error(y_test, pred) ** 0.5})
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    coefs = pd.DataFrame({n: m.named_steps["model"].coef_ for n, (m, _) in models.items()}, index=SPEND_FEATURES)
    print("\n== standardised coefficients\n" + coefs.round(3).to_string())
    zero = coefs.index[coefs["lasso"] == 0].tolist()
    print(f"\n== (c) Lasso coefficients exactly zero: {zero}")

    print("\n== (d) stability over five 80% subsamples of the training rows")
    j = SPEND_FEATURES.index("hours_watched_per_week")
    lin_c, ridge_c = [], []
    for k in range(5):
        sub = X_train.sample(frac=0.8, random_state=k)
        y_sub = y_train.loc[sub.index]
        lin_c.append(pipe(LinearRegression()).fit(sub, y_sub).named_steps["model"].coef_[j])
        ridge_c.append(pipe(Ridge(alpha=30)).fit(sub, y_sub).named_steps["model"].coef_[j])
    print(f"linear regression coefficient of hours_watched_per_week: {np.round(lin_c, 2).tolist()}")
    print(f"Ridge(alpha=30) coefficient of hours_watched_per_week:   {np.round(ridge_c, 2).tolist()}")
    print(f"population std (ddof=0): linear {np.std(lin_c):.2f}, ridge {np.std(ridge_c):.2f}")
    print(f"sample std (ddof=1):     linear {np.std(lin_c, ddof=1):.2f}, ridge {np.std(ridge_c, ddof=1):.2f}")


if __name__ == "__main__":
    main()
