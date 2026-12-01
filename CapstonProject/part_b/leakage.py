"""Part B task 2 (c): prove the leakage damage.

Trains RandomForestClassifier(n_estimators=100, random_state=42) with and without
closure_request_logged / next_cycle_recharge_inr; reports validation accuracy and churn-class F1.
closure_request_logged is a categorical column; next_cycle_recharge_inr is numeric and its
blanks are left missing so the pipeline's median imputer handles them.
Run:    python -m part_b.leakage
"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

from config import RANDOM_STATE
from features import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET
from part_b.dataset import load_splits
from part_b.preprocess import make_preprocessor


def score(extra_numeric, extra_categorical):
    """Validation (accuracy, churn F1) of a random forest on the features plus the given extra columns."""
    train, val, _ = load_splits()
    cols = FEATURES + extra_numeric + extra_categorical
    model = Pipeline([
        ("pre", make_preprocessor(NUMERIC_FEATURES + extra_numeric, CATEGORICAL_FEATURES + extra_categorical)),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)),
    ]).fit(train[cols], train[TARGET])
    pred = model.predict(val[cols])
    return accuracy_score(val[TARGET], pred), f1_score(val[TARGET], pred)


def main():
    acc, f1 = score(["next_cycle_recharge_inr"], ["closure_request_logged"])
    print(f"with the two leakage columns:    accuracy {acc:.3f}, churn F1 {f1:.3f}")
    acc, f1 = score([], [])
    print(f"without the two leakage columns: accuracy {acc:.3f}, churn F1 {f1:.3f}")


if __name__ == "__main__":
    main()
