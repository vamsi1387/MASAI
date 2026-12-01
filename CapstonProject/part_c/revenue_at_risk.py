"""Part C task 4 (2 marks): revenue at risk.

revenue_at_risk_inr = churn_probability * predicted_next_recharge_inr (best Ridge pipeline),
for all 480 test subscribers; keep the 15 highest.
Reads:  outputs/test_scores.csv, outputs/segments.csv
Writes: outputs/retention_priority.csv
        (subscriber_id, churn_probability, predicted_next_recharge_inr, revenue_at_risk_inr, segment_name, churned)
Run:    python -m part_c.revenue_at_risk
"""
import pandas as pd

from config import OUTPUT_DIR
from part_c.cluster import load_subscribers
from part_c.segments import SEGMENTS_PATH
from part_c.spend_model import SPEND_FEATURES, fit_spend_models, spend_split

PRIORITY_PATH = OUTPUT_DIR / "retention_priority.csv"
TEST_SCORES_PATH = OUTPUT_DIR / "test_scores.csv"
TOP_N = 15


def main():
    scores = pd.read_csv(TEST_SCORES_PATH)
    segments = pd.read_csv(SEGMENTS_PATH)[["subscriber_id", "segment_name"]]
    subs = load_subscribers().set_index("subscriber_id")

    X_train, _, y_train, _ = spend_split()
    ridge = fit_spend_models(X_train, y_train)["ridge"][0]

    # predict for every test subscriber, including those who left (their true next-cycle amount is blank)
    table = scores.merge(segments, on="subscriber_id", how="left")
    table["predicted_next_recharge_inr"] = ridge.predict(subs.loc[table["subscriber_id"], SPEND_FEATURES])
    table["revenue_at_risk_inr"] = table["churn_probability"] * table["predicted_next_recharge_inr"]

    top = (table.sort_values("revenue_at_risk_inr", ascending=False).head(TOP_N)
           [["subscriber_id", "churn_probability", "predicted_next_recharge_inr", "revenue_at_risk_inr",
             "segment_name", "churned"]])
    top.to_csv(PRIORITY_PATH, index=False)

    print(top.round(3).to_string(index=False))
    n_churned = int(top["churned"].sum())
    print(f"\n{len(top)} subscribers; sum of revenue at risk INR {top['revenue_at_risk_inr'].sum():,.2f}; "
          f"{n_churned} of {len(top)} actually churned (base rate {scores['churned'].mean():.1%})")
    print(f"churn_probability range {top['churn_probability'].min():.3f}-{top['churn_probability'].max():.3f}; "
          f"segments: {top['segment_name'].value_counts().to_dict()}")
    assert n_churned >= 9, "priority list must contain at least 9 churners"


if __name__ == "__main__":
    main()
