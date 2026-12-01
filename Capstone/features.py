"""Feature building shared by Part B (training) and Part D task 5 (re-scoring).

Both must call the same function, otherwise the saved model sees different
features at scoring time than it saw in training.
"""
import pandas as pd

from config import SNAPSHOT

NUMERIC_FEATURES = [
    "tenure_months", "age", "add_on_count", "monthly_recharge_inr",
    "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d",
    "n_success_6m", "n_failed_6m", "recency_days",
]
CATEGORICAL_FEATURES = ["city", "plan_id", "payment_mode", "auto_renew"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
LEAKAGE_COLUMNS = ["closure_request_logged", "next_cycle_recharge_inr"]
TARGET = "churned"


def recharge_features(recharges):
    """Per-subscriber n_success_6m, n_failed_6m, recency_days as of config.SNAPSHOT.

    The window is the six monthly cycles ending on the snapshot date. recency_days is
    missing for a subscriber with no successful recharge; the counts of subscribers with
    no recharge rows are filled with 0 by build_features.
    """
    snap = pd.Timestamp(SNAPSHOT)
    r = recharges.assign(recharge_date=pd.to_datetime(recharges["recharge_date"]))
    r = r[(r["recharge_date"] <= snap) & (r["recharge_date"] > snap - pd.DateOffset(months=6))]
    ok = r[r["status"] == "success"]
    out = pd.DataFrame({
        "n_success_6m": ok.groupby("subscriber_id").size(),
        "n_failed_6m": r[r["status"] == "failed"].groupby("subscriber_id").size(),
        "recency_days": (snap - ok.groupby("subscriber_id")["recharge_date"].max()).dt.days,
    })
    return out.rename_axis("subscriber_id").reset_index()


def build_features(subscribers, recharges):
    """Return the modelling table: subscribers (all columns) joined with the recharge features."""
    table = subscribers.merge(recharge_features(recharges), on="subscriber_id", how="left")
    table[["n_success_6m", "n_failed_6m"]] = table[["n_success_6m", "n_failed_6m"]].fillna(0).astype(int)
    return table
