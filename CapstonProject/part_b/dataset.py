"""Part B task 2 (a, b): modelling table and the three-way split.

load_splits() -> train, val, test
  20% test (stratified, random_state=42), then 25% of the rest as validation.
  Each is a DataFrame holding every column of the modelling table (features, leakage
  columns, subscriber_id, churned); callers select what they need.
Reads:  data/clean/subscribers.csv, data/clean/recharges.csv (via features.build_features)
Run:    python -m part_b.dataset      (prints split sizes and churner counts)
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from config import CLEAN_DIR, RANDOM_STATE
from features import TARGET, build_features


def load_table():
    """Subscribers joined with their recharge features as of the snapshot date."""
    subs = pd.read_csv(CLEAN_DIR / "subscribers.csv")
    rech = pd.read_csv(CLEAN_DIR / "recharges.csv")
    return build_features(subs, rech)


def load_splits():
    """Return (train, val, test): 60/20/20, stratified on churned, random_state=42."""
    table = load_table()
    rest, test = train_test_split(table, test_size=0.2, stratify=table[TARGET], random_state=RANDOM_STATE)
    train, val = train_test_split(rest, test_size=0.25, stratify=rest[TARGET], random_state=RANDOM_STATE)
    return train, val, test


def main():
    table = load_table()
    print(f"modelling table: {table.shape}; recency_days missing for {int(table['recency_days'].isna().sum())} subscribers")
    print(f"class balance: {int(table[TARGET].sum())} of {len(table)} churned ({table[TARGET].mean():.2%})")
    for name, part in zip(("train", "val", "test"), load_splits()):
        print(f"{name}: {len(part)} rows, {int(part[TARGET].sum())} churners")


if __name__ == "__main__":
    main()
