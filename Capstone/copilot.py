"""Part D task 5: the Retention Copilot.

build_brief(subscriber_id) -> dict with the facts, the validated RetentionBrief (or None) and a status
  reads tenure/failed recharges from SQLite, re-scores with features.py and the
  saved model, picks segment, retrieves policy chunks, calls the model, validates.
Run:  python copilot.py   (writes outputs/retention_briefs.jsonl for the 15 priority subscribers)
Offline run (embedding model already cached): HF_HUB_OFFLINE=1 python copilot.py
"""
import json
import sqlite3
from collections import Counter
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser

import llm_client
import mock_llm
from config import DB_PATH, OUTPUT_DIR, POLICY_DIR, SNAPSHOT
from features import FEATURES, NUMERIC_FEATURES, build_features
from part_d import rag
from part_d.schemas import RetentionBrief

MODEL_PATH = OUTPUT_DIR / "churn_model.joblib"
PRIORITY_PATH = OUTPUT_DIR / "retention_priority.csv"
SEGMENTS_PATH = OUTPUT_DIR / "segments.csv"
BRIEFS_PATH = OUTPUT_DIR / "retention_briefs.jsonl"
HIGH, MEDIUM = 0.40, 0.20
MAX_RETRIES = 2
PROBABILITY_DECIMALS = 4

SYSTEM = (
    "RETENTION BRIEF. You write a retention brief for one subscriber. Reply with one JSON object only, "
    "no other text, and use only the policy context given by the user.\n{format_instructions}"
)
parser = PydanticOutputParser(pydantic_object=RetentionBrief)
SYSTEM_MESSAGE = SYSTEM.replace("{format_instructions}", parser.get_format_instructions())


@lru_cache(maxsize=1)
def saved_model():
    """The Part B pipeline saved by part_b.persist, loaded once."""
    return joblib.load(MODEL_PATH)


def risk_band(probability):
    """High if the probability is at least 0.40, Medium if at least 0.20, otherwise Low."""
    return "High" if probability >= HIGH else "Medium" if probability >= MEDIUM else "Low"


def feature_row(subscriber_id, con):
    """The subscriber's full feature row, built with the same function as Part B from SQL reads.

    SQLite NULLs arrive as Python None; they are converted to NaN so the pipeline's imputers see
    them as missing (a missing payment_mode must not be treated as a category).
    """
    subs = pd.read_sql_query("SELECT * FROM subscribers WHERE subscriber_id = ?", con, params=[subscriber_id])
    rech = pd.read_sql_query("SELECT * FROM recharges WHERE subscriber_id = ?", con, params=[subscriber_id])
    row = build_features(subs, rech).replace({None: np.nan})
    row[NUMERIC_FEATURES] = row[NUMERIC_FEATURES].astype(float)
    return row


def failed_recharges_6m(subscriber_id, con):
    """Number of failed recharges in the six months to the snapshot date, counted directly in SQL."""
    start = (pd.Timestamp(SNAPSHOT) - pd.DateOffset(months=6)).date().isoformat()
    (n,) = con.execute(
        "SELECT COALESCE(SUM(status = 'failed'), 0) FROM recharges "
        "WHERE subscriber_id = ? AND recharge_date > ? AND recharge_date <= ?",
        (subscriber_id, start, SNAPSHOT.isoformat())).fetchone()
    return int(n)


def user_message(facts, hits):
    """User message: FACTS block, blank line, POLICY CONTEXT with each chunk preceded by [<file name>]."""
    lines = [f"subscriber_id: {facts['subscriber_id']}", f"risk_band: {facts['risk_band']}",
             f"tenure_months: {facts['tenure_months']}", f"failed_recharges_6m: {facts['failed_recharges_6m']}",
             f"segment: {facts['segment']}"]
    context = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
    return "FACTS:\n" + "\n".join(lines) + "\n\nPOLICY CONTEXT:\n" + context


def check_consistency(brief, facts):
    """Our own checks on a parsed brief; raises ValueError describing the first problem."""
    if brief.subscriber_id != facts["subscriber_id"]:
        raise ValueError(f"subscriber_id {brief.subscriber_id!r} does not match {facts['subscriber_id']!r}")
    if brief.risk_band != facts["risk_band"]:
        raise ValueError(f"risk_band {brief.risk_band!r} does not match {facts['risk_band']!r}")
    if brief.policy_source not in {p.name for p in POLICY_DIR.glob("*.txt")}:
        raise ValueError(f"policy_source {brief.policy_source!r} is not a policy file")


def build_brief(subscriber_id):
    """Build and validate the retention brief for one subscriber. Never raises on a bad model reply.

    Returns {"subscriber_id", "facts", "status", "attempts", "brief"}; status is "valid", "valid_after_retry"
    or "manual_review" (brief is None).
    """
    priority = pd.read_csv(PRIORITY_PATH).set_index("subscriber_id")
    segments = pd.read_csv(SEGMENTS_PATH).set_index("subscriber_id")
    with sqlite3.connect(DB_PATH) as con:
        row = feature_row(subscriber_id, con)
        tenure = int(con.execute("SELECT tenure_months FROM subscribers WHERE subscriber_id = ?",
                                 (subscriber_id,)).fetchone()[0])
        failed = failed_recharges_6m(subscriber_id, con)
    assert failed == int(row["n_failed_6m"].iloc[0]), "SQL count and feature row disagree on failed recharges"

    probability = float(priority.loc[subscriber_id, "churn_probability"])
    rescored = float(saved_model().predict_proba(row[FEATURES])[0, 1])
    assert round(probability, PROBABILITY_DECIMALS) == round(rescored, PROBABILITY_DECIMALS), \
        f"{subscriber_id}: file {probability:.6f} vs re-scored {rescored:.6f}"

    facts = {"subscriber_id": subscriber_id, "risk_band": risk_band(probability), "tenure_months": tenure,
             "failed_recharges_6m": failed, "segment": segments.loc[subscriber_id, "segment_name"],
             "churn_probability": round(probability, 6)}
    query = (f"retention offer for a {facts['risk_band']} risk subscriber with {tenure} months tenure "
             f"and {failed} failed recharges")
    hits = rag.retrieve(query, k=3)

    messages = [{"role": "system", "content": SYSTEM_MESSAGE},
                {"role": "user", "content": user_message(facts, hits)}]
    for attempt in range(1, MAX_RETRIES + 2):
        reply = llm_client.call_llm(messages)
        try:
            brief = parser.parse(reply)
            check_consistency(brief, facts)
        except (OutputParserException, ValueError) as err:
            messages += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": f"VALIDATION ERROR: {err}"}]
            continue
        status = "valid" if attempt == 1 else "valid_after_retry"
        return {"subscriber_id": subscriber_id, "facts": facts, "status": status, "attempts": attempt, "brief": brief}
    return {"subscriber_id": subscriber_id, "facts": facts, "status": "manual_review", "attempts": MAX_RETRIES + 1,
            "brief": None}


def expected_action(facts):
    """The action the retention-offers policy dictates for these facts."""
    if facts["risk_band"] != "High":
        return "No retention offer applies; keep monitoring the account."
    if facts["failed_recharges_6m"] >= 3:
        return "Offer an auto-renew setup call and a 7 day grace extension."
    if facts["tenure_months"] >= 12:
        return "Offer a loyalty discount of 15 percent on the next three recharges."
    return "Offer a free add-on pack for 2 months."


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ids = pd.read_csv(PRIORITY_PATH)["subscriber_id"].tolist()
    mock_llm.reset()
    llm_client.reset_stats()
    results = [build_brief(sid) for sid in ids]

    with open(BRIEFS_PATH, "w") as f:
        for r in results:
            f.write(json.dumps({"subscriber_id": r["subscriber_id"], "facts": r["facts"], "status": r["status"],
                                "attempts": r["attempts"],
                                "brief": json.loads(r["brief"].model_dump_json()) if r["brief"] else None}) + "\n")

    valid = [r for r in results if r["brief"]]
    print(f"briefs: {len(results)}; valid and consistent: {len(valid)}; "
          f"rate-limited responses recovered: {llm_client.STATS['rate_limited_recovered']}")
    print("per risk band:", dict(Counter(r["brief"].risk_band for r in valid)))
    print("per recommended action:")
    for action, n in Counter(r["brief"].recommended_action for r in valid).items():
        print(f"  {n} x {action}")
    print("policy_source:", dict(Counter(r["brief"].policy_source for r in valid)))
    followed = sum(r["brief"].recommended_action == expected_action(r["facts"]) for r in valid)
    print(f"briefs whose action follows the policy rule: {followed} of {len(valid)}")
    print("\nsubscriber | band | probability | tenure | failed | action")
    for r in valid:
        f_ = r["facts"]
        print(f"{r['subscriber_id']} | {f_['risk_band']} | {f_['churn_probability']:.3f} | {f_['tenure_months']} | "
              f"{f_['failed_recharges_6m']} | {r['brief'].recommended_action}")


if __name__ == "__main__":
    main()
