"""Part A task 2 (3 marks): audit the raw subscribers.csv and recharges.csv.

Reads:  data/raw/*.csv
Prints: shape, dtypes, missing count and % per column, plus the headline audit figures.
Does not modify any data.
Run:    python -m part_a.audit_raw
"""
import pandas as pd

from config import RAW_DIR


def column_audit(df):
    """Per-column dtype, missing count and missing percentage."""
    missing = df.isna().sum()
    return pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": missing,
        "missing_pct": (missing / len(df) * 100).round(2),
    })


def headline_figures(subs, rech):
    """The specific counts the brief asks for, as a {label: value} dict."""
    amount_num = pd.to_numeric(rech["amount_inr"], errors="coerce")
    return {
        "subscribers rows": len(subs),
        "subscribers exact duplicate rows": int(subs.duplicated().sum()),
        "subscribers distinct subscriber_id": subs["subscriber_id"].nunique(),
        "subscribers blank age": int(subs["age"].isna().sum()),
        "subscribers age outside 10-100": int(((subs["age"] < 10) | (subs["age"] > 100)).sum()),
        "subscribers blank payment_mode": int(subs["payment_mode"].isna().sum()),
        "subscribers distinct raw city spellings": subs["city"].nunique(),
        "subscribers distinct raw auto_renew spellings": subs["auto_renew"].nunique(),
        "subscribers blank next_cycle_recharge_inr": int(subs["next_cycle_recharge_inr"].isna().sum()),
        "recharges rows": len(rech),
        "recharges exact duplicate rows": int(rech.duplicated().sum()),
        "recharges distinct recharge_id": rech["recharge_id"].nunique(),
        "recharges amount_inr not plain numbers": int(amount_num.isna().sum()),
        "recharges distinct raw status spellings": rech["status"].nunique(),
        "recharges subscriber_id not in subscribers.csv": int((~rech["subscriber_id"].isin(subs["subscriber_id"])).sum()),
    }


def main():
    subs = pd.read_csv(RAW_DIR / "subscribers.csv")
    rech = pd.read_csv(RAW_DIR / "recharges.csv")
    for name, df in (("subscribers.csv", subs), ("recharges.csv", rech)):
        print(f"\n== {name}: shape {df.shape}")
        print(column_audit(df).to_string())
    print("\n== headline figures")
    for label, value in headline_figures(subs, rech).items():
        print(f"{label}: {value}")


if __name__ == "__main__":
    main()
