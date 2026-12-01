"""Part B task 7 (4 marks): explain, persist and score.

(a) top-5 random-forest importances and logistic-regression coefficient signs
(b) joblib.dump the selected pipeline -> outputs/churn_model.joblib; reload and check identical predictions
(c) write outputs/test_scores.csv (subscriber_id, churn_probability, churned) for the 480 test subscribers
(d) the order in which the training, validation and test sets were used
Run:    python -m part_b.persist
"""
import joblib
import numpy as np
import pandas as pd

from config import OUTPUT_DIR
from features import FEATURES, TARGET
from part_b.threshold import select_model

MODEL_PATH = OUTPUT_DIR / "churn_model.joblib"
SCORES_PATH = OUTPUT_DIR / "test_scores.csv"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    res = select_model()
    selected = res["selected"]
    model = res["searches"][selected].best_estimator_
    threshold = res["chosen"][selected][0]
    test = res["test"]

    # (a) explanations
    rf = res["searches"]["random forest"].best_estimator_
    names = rf.named_steps["pre"].get_feature_names_out()
    top = pd.Series(rf.named_steps["clf"].feature_importances_, index=names).sort_values(ascending=False)
    print("== top 5 random-forest feature importances")
    print(top.head(5).round(3).to_string())
    lr = res["searches"]["logistic regression"].best_estimator_
    coefs = pd.Series(lr.named_steps["clf"].coef_[0], index=lr.named_steps["pre"].get_feature_names_out())
    print("\n== logistic-regression coefficients (standardised numeric features)")
    print(coefs[["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m",
                 "num__recency_days", "num__hours_watched_per_week"]].round(3).to_string())

    # (b) persist and reload
    joblib.dump(model, MODEL_PATH)
    reloaded = joblib.load(MODEL_PATH)
    original = model.predict_proba(test[FEATURES])[:, 1]
    again = reloaded.predict_proba(test[FEATURES])[:, 1]
    assert np.array_equal(original, again), "reloaded model gives different probabilities"
    assert np.array_equal(original >= threshold, again >= threshold)
    print(f"\nsaved {selected} pipeline to {MODEL_PATH.name}; reloaded probabilities identical on {len(test)} test rows")

    # (c) test scores
    scores = pd.DataFrame({"subscriber_id": test["subscriber_id"].to_numpy(),
                           "churn_probability": again,
                           "churned": test[TARGET].to_numpy()})
    scores.to_csv(SCORES_PATH, index=False)
    print(f"wrote {SCORES_PATH.name}: {scores.shape[0]} rows, columns {list(scores.columns)}")

    # (d) order of use
    print("\norder of use: 1) imputer, scaler, encoder and models fit on the training rows only "
          "(the grid searches cross-validate inside those rows); "
          "2) validation rows used for the baseline comparison, the cost-optimal thresholds and the model choice; "
          "3) test rows scored once, after the thresholds and the model were fixed.")


if __name__ == "__main__":
    main()
