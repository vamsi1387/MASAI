"""Part A task 5 (5 marks): store the clean tables in SQLite and run the four queries.

Reads:  data/clean/*.csv, sql/queries.sql
Writes: data/tataplay.db (tables subscribers, recharges, plans)
Runs:   Q1 revenue by plan, Q2 never-recharged subscribers, Q3 rank within city,
        Q4 running total for TP00010 -- all from Python against the db.
Run:    python -m part_a.store_and_query
"""
import re
import sqlite3

import pandas as pd

from config import CLEAN_DIR, DB_PATH, QUERIES_SQL


def build_database():
    """Write the three clean tables to data/tataplay.db, replacing any previous copy."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as con:
        for table in ("subscribers", "recharges", "plans"):
            pd.read_csv(CLEAN_DIR / f"{table}.csv").to_sql(table, con, if_exists="replace", index=False)


def load_queries():
    """Split sql/queries.sql into {name: statement} at the '-- name:' markers."""
    parts = re.split(r"^-- name:\s*(\w+)\s*$", QUERIES_SQL.read_text(), flags=re.M)
    return {name: sql.strip() for name, sql in zip(parts[1::2], parts[2::2])}


def run_queries():
    """Run the four queries; return {name: DataFrame}."""
    queries = load_queries()
    with sqlite3.connect(DB_PATH) as con:
        return {name: pd.read_sql_query(sql, con) for name, sql in queries.items()}


def main():
    build_database()
    results = run_queries()

    q1 = results["q1_revenue_by_plan"]
    print("== Q1 revenue by plan\n" + q1.to_string(index=False))
    by_plan = (pd.read_csv(CLEAN_DIR / "recharges.csv")
               .query("status == 'success'")
               .merge(pd.read_csv(CLEAN_DIR / "subscribers.csv")[["subscriber_id", "plan_id"]], on="subscriber_id")
               .merge(pd.read_csv(CLEAN_DIR / "plans.csv")[["plan_id", "plan_name"]], on="plan_id")
               .groupby("plan_name")["amount_inr"].agg(["sum", "mean"]))
    row = q1.iloc[0]
    check = by_plan.loc[row["plan_name"]]
    assert check["sum"] == row["total_revenue_inr"] and round(check["mean"], 2) == row["avg_recharge_inr"]
    print(f"pandas groupby confirms {row['plan_name']}: sum {int(check['sum']):,}, mean {check['mean']:.2f}")

    q2 = results["q2_never_recharged"]
    print(f"\n== Q2 never successfully recharged: {len(q2)} subscribers, "
          f"{int((q2['tenure_months'] == 0).sum())} with tenure_months = 0")

    q3 = results["q3_rank_within_city"]
    print("\n== Q3 subscribers with RANK() = 1 per city\n" + q3[q3["rnk"] == 1].groupby("city").size().to_string())
    print("ROW_NUMBER() = 1 per city:", q3[q3["row_num"] == 1].groupby("city").size().unique().tolist())
    print("Kolkata first four rows\n" + q3[q3["city"] == "Kolkata"].head(4).to_string(index=False))

    q4 = results["q4_running_total_tp00010"]
    print(f"\n== Q4 TP00010: {len(q4)} rows, running total ends at {int(q4['running_total_inr'].iloc[-1]):,}")
    print(q4.to_string(index=False))


if __name__ == "__main__":
    main()
