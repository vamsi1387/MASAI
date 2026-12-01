"""Part A tasks 3 and 4 (6 marks): clean subscribers and recharges in pandas.

Reads:  data/raw/*.csv
Writes: data/clean/subscribers.csv, data/clean/recharges.csv, data/clean/plans.csv
Rules:  never fill missing values here (imputation belongs inside the Part B pipeline).
        Log every rule and how many rows/values it changed, for the README.
Run:    python -m part_a.clean_data
"""
import pandas as pd

from config import CLEAN_DIR, RAW_DIR

CITY_MAP = {
    "chennai": "Chennai", "madras": "Chennai",
    "mumbai": "Mumbai", "bombay": "Mumbai",
    "bengaluru": "Bengaluru", "bangalore": "Bengaluru",
    "delhi": "Delhi", "new delhi": "Delhi",
    "hyderabad": "Hyderabad", "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata", "calcutta": "Kolkata",
}
AUTO_RENEW_MAP = {"y": "Yes", "yes": "Yes", "n": "No", "no": "No"}
AGE_MIN, AGE_MAX = 10, 100


def clean_subscribers(df, log):
    """Dedupe, standardise city and auto_renew, null impossible ages. No imputation."""
    df = df.copy()
    n = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    log.append(("subscribers: drop exact duplicate rows", n - len(df)))

    city = df["city"].str.strip().str.lower().map(CITY_MAP)
    assert city.notna().all(), "unmapped city spelling"
    log.append(("subscribers: city spelling changed", int((city != df["city"]).sum())))
    df["city"] = city

    auto = df["auto_renew"].str.strip().str.lower().map(AUTO_RENEW_MAP)
    assert auto.notna().all(), "unmapped auto_renew spelling"
    log.append(("subscribers: auto_renew spelling changed", int((auto != df["auto_renew"]).sum())))
    df["auto_renew"] = auto

    bad_age = df["age"].notna() & ~df["age"].between(AGE_MIN, AGE_MAX)
    df.loc[bad_age, "age"] = pd.NA
    log.append((f"subscribers: age outside {AGE_MIN}-{AGE_MAX} set to missing", int(bad_age.sum())))
    df["age"] = df["age"].astype("Int64")
    return df


def clean_recharges(df, subscribers, log):
    """Dedupe, drop orphans, lower-case status, numeric amount, parse date."""
    df = df.copy()
    n = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    log.append(("recharges: drop exact duplicate rows", n - len(df)))

    n = len(df)
    df = df[df["subscriber_id"].isin(subscribers["subscriber_id"])].reset_index(drop=True)
    log.append(("recharges: drop rows whose subscriber_id is not in subscribers", n - len(df)))

    status = df["status"].str.strip().str.lower()
    log.append(("recharges: status spelling lower-cased", int((status != df["status"]).sum())))
    df["status"] = status

    amount = pd.to_numeric(df["amount_inr"], errors="coerce")
    unparsed = amount.isna()
    monthly = df["subscriber_id"].map(subscribers.set_index("subscriber_id")["monthly_recharge_inr"])
    amount[unparsed] = monthly[unparsed]
    assert amount.notna().all()
    log.append(("recharges: amount_inr text rebuilt from subscriber monthly_recharge_inr", int(unparsed.sum())))
    df["amount_inr"] = amount.astype(int)

    df["recharge_date"] = pd.to_datetime(df["recharge_date"], format="%Y-%m-%d")
    return df


def main():
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    log = []
    subs = clean_subscribers(pd.read_csv(RAW_DIR / "subscribers.csv"), log)
    rech = clean_recharges(pd.read_csv(RAW_DIR / "recharges.csv"), subs, log)
    plans = pd.read_csv(RAW_DIR / "plans.csv")

    subs.to_csv(CLEAN_DIR / "subscribers.csv", index=False)
    rech.to_csv(CLEAN_DIR / "recharges.csv", index=False, date_format="%Y-%m-%d")
    plans.to_csv(CLEAN_DIR / "plans.csv", index=False)

    print("== cleaning log")
    for rule, count in log:
        print(f"{rule}: {count}")
    print(f"\nsubscribers: {len(subs)} rows; recharges: {len(rech)} rows; plans: {len(plans)} rows")
    print("\ncity counts:\n" + subs["city"].value_counts().to_string())
    print("\nauto_renew counts:\n" + subs["auto_renew"].value_counts().to_string())
    print(f"\nmissing age: {int(subs['age'].isna().sum())}; missing payment_mode: {int(subs['payment_mode'].isna().sum())}")
    churned = int(subs["churned"].sum())
    print(f"churned: {churned} ({churned / len(subs):.2%})")
    print("\nstatus counts:\n" + rech["status"].value_counts().to_string())
    print(f"\ntotal successful recharge amount INR: {int(rech.loc[rech['status'] == 'success', 'amount_inr'].sum()):,}")


if __name__ == "__main__":
    main()
