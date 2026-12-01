"""Part B task 5 (4 marks): tune with cross-validation on the training rows only.

StratifiedKFold(5, shuffle=True, random_state=42) + GridSearchCV(scoring="f1")
  logistic regression: C in {0.01, 0.1, 1, 10, 100}
  random forest:       n_estimators {50,100,150} x max_depth {3,4,5,6,8} x max_features {3,4,5}  (45 combos, 225 fits)
fit_tuned_models() is reused by threshold.py.
Run:    python -m part_b.tune
"""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from config import RANDOM_STATE
from features import FEATURES, TARGET
from part_b.dataset import load_splits
from part_b.preprocess import make_preprocessor

LR_GRID = {"clf__C": [0.01, 0.1, 1, 10, 100]}
RF_GRID = {"clf__n_estimators": [50, 100, 150], "clf__max_depth": [3, 4, 5, 6, 8], "clf__max_features": [3, 4, 5]}


def fit_tuned_models(train):
    """Grid-search both pipelines on the training rows; returns {"logistic regression": GridSearchCV, "random forest": ...}."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    searches = {
        "logistic regression": GridSearchCV(
            Pipeline([("pre", make_preprocessor()), ("clf", LogisticRegression(max_iter=1000))]),
            LR_GRID, scoring="f1", cv=cv),
        "random forest": GridSearchCV(
            Pipeline([("pre", make_preprocessor()), ("clf", RandomForestClassifier(random_state=RANDOM_STATE))]),
            RF_GRID, scoring="f1", cv=cv, n_jobs=-1),
    }
    for search in searches.values():
        search.fit(train[FEATURES], train[TARGET])
    return searches


def main():
    train, _, _ = load_splits()
    for name, search in fit_tuned_models(train).items():
        res = pd.DataFrame(search.cv_results_)
        n_combos = len(res)
        n_fits = n_combos * search.n_splits_
        best = search.best_index_
        print(f"\n== {name}: {n_combos} combinations, {n_fits} fits")
        print(f"best params: {search.best_params_}")
        print(f"best mean CV F1 {res.loc[best, 'mean_test_score']:.3f}, std {res.loc[best, 'std_test_score']:.3f}")
        if name == "logistic regression":
            print(res[["param_clf__C", "mean_test_score", "std_test_score"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
