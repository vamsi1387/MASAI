"""Part C task 1 (5 marks): K-means over tenure_months, hours_watched_per_week, monthly_recharge_inr.

StandardScaler, then KMeans(n_clusters=K, n_init=10, random_state=42) for K = 2..8;
record inertia and silhouette, choose the final K from {3, 4, 5}.
Reads:  data/clean/subscribers.csv
Run:    python -m part_c.cluster
"""
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from config import CLEAN_DIR, RANDOM_STATE

CLUSTER_FEATURES = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
CHOSEN_K = 4  # see README Part C: elbow flattens after 4, silhouette is level for K=3..5, K=4 gives the clearest business story


def load_subscribers():
    """All 2,400 clean subscribers."""
    return pd.read_csv(CLEAN_DIR / "subscribers.csv")


def fit_kmeans(k, subs=None):
    """Standardise the three features and fit K-means; returns (scaler, kmeans, scaled matrix)."""
    subs = load_subscribers() if subs is None else subs
    scaler = StandardScaler().fit(subs[CLUSTER_FEATURES])
    X = scaler.transform(subs[CLUSTER_FEATURES])
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
    return scaler, km, X


def sweep(subs=None):
    """Inertia and silhouette for K = 2..8, as a DataFrame."""
    rows = []
    for k in range(2, 9):
        _, km, X = fit_kmeans(k, subs)
        rows.append({"K": k, "inertia": km.inertia_, "silhouette": silhouette_score(X, km.labels_)})
    return pd.DataFrame(rows)


def main():
    table = sweep()
    table["inertia_drop_vs_prev"] = -table["inertia"].diff()
    print(table.round(3).to_string(index=False))
    print(f"\nchosen K: {CHOSEN_K}")


if __name__ == "__main__":
    main()
