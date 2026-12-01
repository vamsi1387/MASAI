"""Part B task 4 (4 marks): baseline, simple models and overfitting.

Validation metrics for: majority-class baseline, logistic regression pipeline,
unrestricted decision tree, default random forest (train accuracy vs val F1),
then a decision-tree max_depth sweep 1..10.
Run:    python -m part_b.baselines
"""
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from config import RANDOM_STATE
from features import FEATURES, TARGET
from part_b.dataset import load_splits
from part_b.preprocess import make_preprocessor


def pipeline(clf):
    return Pipeline([("pre", make_preprocessor()), ("clf", clf)])


def main():
    train, val, _ = load_splits()
    X_tr, y_tr, X_va, y_va = train[FEATURES], train[TARGET], val[FEATURES], val[TARGET]

    dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    pred = dummy.predict(X_va)
    print(f"majority-class baseline: accuracy {accuracy_score(y_va, pred):.3f}, churn F1 {f1_score(y_va, pred, zero_division=0):.3f}")

    lr = pipeline(LogisticRegression(max_iter=1000)).fit(X_tr, y_tr)
    pred = lr.predict(X_va)
    print(f"logistic regression: accuracy {accuracy_score(y_va, pred):.3f}, precision {precision_score(y_va, pred):.3f}, "
          f"recall {recall_score(y_va, pred):.3f}, F1 {f1_score(y_va, pred):.3f}")

    print("\nmodel | train accuracy | validation churn F1")
    for name, clf in (("decision tree (unrestricted)", DecisionTreeClassifier(random_state=RANDOM_STATE)),
                      ("random forest (default)", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE))):
        model = pipeline(clf).fit(X_tr, y_tr)
        print(f"{name} | {accuracy_score(y_tr, model.predict(X_tr)):.3f} | {f1_score(y_va, model.predict(X_va)):.3f}")

    print("\nmax_depth | train accuracy | validation churn F1")
    for depth in range(1, 11):
        model = pipeline(DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)).fit(X_tr, y_tr)
        print(f"{depth} | {accuracy_score(y_tr, model.predict(X_tr)):.3f} | {f1_score(y_va, model.predict(X_va)):.3f}")


if __name__ == "__main__":
    main()
