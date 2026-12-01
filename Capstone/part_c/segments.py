"""Part C task 2 (4 marks): profile, name and assign segments.

Per-segment size, mean tenure / hours / recharge and churn rate (label used only to describe);
business name + action; mark Premium (highest recharge) and At-Risk (highest churn);
assign a new subscriber (4 months, 15 h/week, INR 520) by hand and confirm kmeans.predict agrees.
Writes: outputs/segments.csv (subscriber_id, segment_id, segment_name) for all 2,400 subscribers
Run:    python -m part_c.segments
"""
import numpy as np
import pandas as pd

from config import OUTPUT_DIR
from part_c.cluster import CHOSEN_K, CLUSTER_FEATURES, fit_kmeans, load_subscribers

SEGMENTS_PATH = OUTPUT_DIR / "segments.csv"
NEW_SUBSCRIBER = {"tenure_months": 4, "hours_watched_per_week": 15, "monthly_recharge_inr": 520}

ACTIONS = {
    "Premium": "Protect: priority support and early-renewal perks; no discount needed.",
    "At-Risk": "Act first: proactive retention call, auto-renew setup and a retention offer.",
    "Steady Mainstream": "Grow: offer HD upgrade or add-on packs and nudge to auto-renew.",
    "Light Value": "Engage: low-cost content packs and plan-fit advice to lift viewing before they lapse.",
}


def name_segments(profile):
    """Map segment_id -> name from the profile: highest mean recharge is Premium, highest churn is At-Risk,
    of the other two the heavier viewer is Steady Mainstream and the lighter one Light Value."""
    premium = profile["mean_monthly_recharge_inr"].idxmax()
    at_risk = profile["churn_rate"].idxmax()
    assert premium != at_risk, "the Premium and At-Risk segments must differ"
    names = {premium: "Premium", at_risk: "At-Risk"}
    rest = profile.drop(index=[premium, at_risk])
    names[rest["mean_hours_per_week"].idxmax()] = "Steady Mainstream"
    names[rest["mean_hours_per_week"].idxmin()] = "Light Value"
    return names


def profile_segments(subs, labels):
    """Size, mean tenure / weekly hours / monthly recharge, and churn rate of each segment."""
    return subs.assign(segment_id=labels).groupby("segment_id").agg(
        size=("churned", "size"),
        mean_tenure_months=("tenure_months", "mean"),
        mean_hours_per_week=("hours_watched_per_week", "mean"),
        mean_monthly_recharge_inr=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean"),
    )


def assign_by_hand(scaler, km, subscriber):
    """Scale a new subscriber with the fitted scaler, take Euclidean distance to every centroid."""
    raw = np.array([subscriber[c] for c in CLUSTER_FEATURES], dtype=float)
    z = (raw - scaler.mean_) / scaler.scale_
    dist = np.sqrt(((km.cluster_centers_ - z) ** 2).sum(axis=1))
    return dist


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    subs = load_subscribers()
    scaler, km, _ = fit_kmeans(CHOSEN_K, subs)
    profile = profile_segments(subs, km.labels_)
    names = name_segments(profile)
    profile.insert(0, "name", pd.Series(names))
    print(f"== K = {CHOSEN_K}: segment profile\n" + profile.round(2).to_string())
    for name in names.values():
        print(f"{name}: {ACTIONS[name]}")

    out = pd.DataFrame({"subscriber_id": subs["subscriber_id"], "segment_id": km.labels_})
    out["segment_name"] = out["segment_id"].map(names)
    out.to_csv(SEGMENTS_PATH, index=False)
    print(f"\nwrote {SEGMENTS_PATH.name}: {len(out)} rows")

    dist = assign_by_hand(scaler, km, NEW_SUBSCRIBER)
    order = np.argsort(dist)
    nearest = int(order[0])
    predicted = int(km.predict(scaler.transform(pd.DataFrame([NEW_SUBSCRIBER])[CLUSTER_FEATURES]))[0])
    print(f"\n== new subscriber {NEW_SUBSCRIBER}")
    print("distance to each centroid:", {f"{i} ({names[i]})": round(float(d), 2) for i, d in enumerate(dist)})
    print(f"nearest by hand: segment {nearest} ({names[nearest]}) at {dist[nearest]:.2f}; "
          f"next nearest {names[int(order[1])]} at {dist[order[1]]:.2f}")
    print(f"kmeans.predict: segment {predicted}; agrees: {predicted == nearest}")
    assert predicted == nearest


if __name__ == "__main__":
    main()
