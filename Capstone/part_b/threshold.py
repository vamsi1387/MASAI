"""Part B task 6 (6 marks): pick the alert threshold by cost, evaluate once on test.

Threshold search 0.10..0.90 step 0.05 on the VALIDATION set only;
cost = 1200 * missed churners + 300 * needless offers.
Then, once, on the test set: confusion counts, precision, recall, F1, cost,
against the no-action and offer-everybody policies. Select the model by validation cost.
select_model() is reused by persist.py.
Run:    python -m part_b.threshold
"""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from config import COST_MISSED_CHURNER, COST_NEEDLESS_OFFER
from features import FEATURES, TARGET
from part_b.dataset import load_splits
from part_b.tune import fit_tuned_models

THRESHOLDS = np.round(np.arange(0.10, 0.9001, 0.05), 2)


def cost(fn, fp):
    """INR cost of fn missed churners and fp needless offers."""
    return COST_MISSED_CHURNER * fn + COST_NEEDLESS_OFFER * fp


def cost_curve(y_true, proba):
    """Cost at every candidate threshold (predict churn when probability >= threshold)."""
    out = []
    for t in THRESHOLDS:
        tn, fp, fn, tp = confusion_matrix(y_true, proba >= t).ravel()
        out.append(cost(fn, fp))
    return pd.Series(out, index=THRESHOLDS)


def best_threshold(y_true, proba):
    """Cheapest threshold on the given set (the lowest one wins a tie) and its cost."""
    curve = cost_curve(y_true, proba)
    return float(curve.idxmin()), int(curve.min())


def evaluate(y_true, proba, threshold):
    """Confusion counts, precision, recall, F1 and cost at the threshold."""
    tn, fp, fn, tp = confusion_matrix(y_true, proba >= threshold).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "precision": precision, "recall": recall, "f1": f1, "cost": int(cost(fn, fp))}


def select_model():
    """Tune, choose thresholds and the model on validation, then score the test set once.

    Returns a dict with the fitted searches, per-model threshold / validation cost / test
    result, and the name of the selected model (lowest validation cost).
    """
    train, val, test = load_splits()
    searches = fit_tuned_models(train)

    val_proba = {n: s.predict_proba(val[FEATURES])[:, 1] for n, s in searches.items()}
    curves = {n: cost_curve(val[TARGET], p) for n, p in val_proba.items()}
    chosen = {n: best_threshold(val[TARGET], p) for n, p in val_proba.items()}
    selected = min(chosen, key=lambda n: chosen[n][1])

    # the test set is first touched here, after thresholds and the model are fixed
    test_proba = {n: s.predict_proba(test[FEATURES])[:, 1] for n, s in searches.items()}
    test_results = {n: evaluate(test[TARGET], test_proba[n], chosen[n][0]) for n in searches}
    return {"searches": searches, "curves": curves, "chosen": chosen, "selected": selected,
            "test_results": test_results, "test_proba": test_proba, "test": test}


def main():
    res = select_model()
    print("== validation cost by threshold (INR)")
    print(pd.DataFrame(res["curves"]).rename_axis("threshold").to_string())
    for name, (t, c) in res["chosen"].items():
        print(f"{name}: threshold {t:.2f}, validation cost INR {c:,}")

    test = res["test"]
    n_churn, n_stay = int(test[TARGET].sum()), int((1 - test[TARGET]).sum())
    no_action = COST_MISSED_CHURNER * n_churn
    offer_all = COST_NEEDLESS_OFFER * n_stay
    print(f"\n== test set (once): no action INR {no_action:,}; offer everybody INR {offer_all:,}")
    print(pd.DataFrame(res["test_results"]).T.round(3).to_string())

    sel = res["selected"]
    r = res["test_results"][sel]
    print(f"\nselected model (lowest validation cost): {sel}")
    print(f"cost {r['cost']:,} = {r['cost'] / no_action:.0%} of no-action; recall {r['recall']:.3f}; F1 {r['f1']:.3f}")
    assert r["cost"] <= 0.60 * no_action and r["recall"] >= 0.55 and r["f1"] >= 0.50, "selected model misses a test bar"
    print("all three test bars met (cost <= 60% of no-action, recall >= 0.55, F1 >= 0.50)")


if __name__ == "__main__":
    main()
