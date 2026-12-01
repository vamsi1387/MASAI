"""Part B task 3 (3 marks): leakage-free preprocessing.

make_preprocessor() -> ColumnTransformer
  numeric:     SimpleImputer(median) -> StandardScaler
  categorical: SimpleImputer(most_frequent) -> OneHotEncoder(handle_unknown="ignore")
Fit on training rows only; every later model is a Pipeline containing this.
Run:    python -m part_b.preprocess   (output column count, learned median age, scaler vs full-data mean tenure)
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES
from part_b.dataset import load_splits, load_table


def make_preprocessor(numeric=NUMERIC_FEATURES, categorical=CATEGORICAL_FEATURES):
    """Unfitted ColumnTransformer; the column lists can be extended (leakage experiment)."""
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), list(numeric)),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), list(categorical)),
    ])


def main():
    train, val, test = load_splits()
    pre = make_preprocessor().fit(train[FEATURES])
    out = pre.transform(train[FEATURES])
    out = out.toarray() if hasattr(out, "toarray") else out
    print(f"output columns: {out.shape[1]}")
    age_idx = NUMERIC_FEATURES.index("age")
    ten_idx = NUMERIC_FEATURES.index("tenure_months")
    num = pre.named_transformers_["num"]
    print(f"median age learned by the imputer: {num['impute'].statistics_[age_idx]}")
    print(f"scaler mean tenure (train rows): {num['scale'].mean_[ten_idx]:.2f}; "
          f"full-data mean tenure: {load_table()['tenure_months'].mean():.2f}")
    for name, part in (("train", train), ("val", val), ("test", test)):
        res = pre.transform(part[FEATURES])
        res = res.toarray() if hasattr(res, "toarray") else res
        print(f"{name}: shape {res.shape}, missing values after transform: {int(np.isnan(res).sum())}")


if __name__ == "__main__":
    main()
