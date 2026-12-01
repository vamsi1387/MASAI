"""check_references.py -- compare this repository's results with the brief's reference checkpoints.

Run from the repository root AFTER the README's Reproduce commands (it reads the generated files and
recomputes the cheap numbers; it does not rewrite any output):

    python check_references.py              # all Parts
    python check_references.py A C          # selected Parts
    python check_references.py --fast       # skip the slow checks (grid search, embedding model)

Offline, with the embedding model already cached:  HF_HUB_OFFLINE=1 python check_references.py

Every line is PASS or FAIL with the actual value, the reference and the tolerance the brief states
("exact" = equal). The exit status is 1 if any check fails. Standard library plus the project's own libraries only.
"""
import hashlib
import json
import sqlite3
import sys
from collections import Counter

import joblib
import numpy as np
import pandas as pd

from config import CLEAN_DIR, DB_PATH, OUTPUT_DIR, POLICY_DIR, RAW_DIR, ROOT

RESULTS = []  # (ok, name)
SUPPLIED_SHA256 = {
    "generate_data.py": "488ef67f81bc6129df8afd788ea3ffcfbbf47c9a584bdae4c7505617e521d7aa",
    "mock_llm.py": "479540e09ba63011a2e603b32583aacb0339210c264be0295a0b296b809d3ffb",
}


def check(name, actual, expected, tol=0.0, rel=False):
    """Record and print one PASS/FAIL. Numbers pass within tol (absolute, or a fraction of expected if rel)."""
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        allowed = abs(expected) * tol if rel else tol
        ok = abs(actual - expected) <= allowed + 1e-9
        shown = f"{actual:,.4g}" if isinstance(actual, float) else f"{actual:,}"
        note = "exact" if tol == 0 else (f"+/-{tol:.0%}" if rel else f"+/-{tol}")
        detail = f"{shown} (reference {expected:,} {note})"
    else:
        ok = actual == expected
        detail = f"{actual!r} (reference {expected!r})"
    RESULTS.append((ok, name))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")


def section(title):
    print(f"\n=== {title}")


def need(paths):
    """Stop early with a clear message if the Reproduce commands have not been run."""
    missing = [str(p.relative_to(ROOT)) for p in paths if not p.exists()]
    if missing:
        print("Missing generated files:\n  " + "\n  ".join(missing) +
              "\nRun the README's Reproduce commands first.")
        sys.exit(2)


# --------------------------------------------------------------------------------------- supplied files
def supplied_files():
    section("Supplied files unmodified")
    for name, expected in SUPPLIED_SHA256.items():
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        check(f"{name} sha256 matches the extracted original", actual, expected)


# --------------------------------------------------------------------------------------------- Part A
def part_a():
    from part_a import audit_raw, clean_data, store_and_query
    section("Part A: raw audit")
    raw_s, raw_r = pd.read_csv(RAW_DIR / "subscribers.csv"), pd.read_csv(RAW_DIR / "recharges.csv")
    reference = {
        "subscribers rows": 2415, "subscribers exact duplicate rows": 15, "subscribers distinct subscriber_id": 2400,
        "subscribers blank age": 99, "subscribers age outside 10-100": 6, "subscribers blank payment_mode": 116,
        "subscribers distinct raw city spellings": 22, "subscribers distinct raw auto_renew spellings": 6,
        "subscribers blank next_cycle_recharge_inr": 516, "recharges rows": 13055,
        "recharges exact duplicate rows": 60, "recharges distinct recharge_id": 12995,
        "recharges amount_inr not plain numbers": 366, "recharges distinct raw status spellings": 6,
        "recharges subscriber_id not in subscribers.csv": 10,
    }
    for label, value in audit_raw.headline_figures(raw_s, raw_r).items():
        check(label, value, reference[label])

    section("Part A: cleaned tables")
    need([CLEAN_DIR / "subscribers.csv", CLEAN_DIR / "recharges.csv", CLEAN_DIR / "plans.csv", DB_PATH])
    subs, rech = pd.read_csv(CLEAN_DIR / "subscribers.csv"), pd.read_csv(CLEAN_DIR / "recharges.csv")
    check("clean subscribers rows", len(subs), 2400)
    check("city counts", subs["city"].value_counts().to_dict(),
          {"Mumbai": 524, "Delhi": 436, "Chennai": 391, "Bengaluru": 386, "Hyderabad": 262, "Pune": 245, "Kolkata": 156})
    check("auto_renew counts", subs["auto_renew"].value_counts().to_dict(), {"No": 1355, "Yes": 1045})
    check("missing age", int(subs["age"].isna().sum()), 104)
    check("missing payment_mode", int(subs["payment_mode"].isna().sum()), 114)
    check("churned subscribers", int(subs["churned"].sum()), 514)
    check("churn rate", round(float(subs["churned"].mean()) * 100, 2), 21.42)
    check("clean recharges rows", len(rech), 12985)
    check("status counts", rech["status"].value_counts().to_dict(), {"success": 11442, "failed": 1422, "pending": 121})
    check("total successful recharge amount INR", int(rech.loc[rech["status"] == "success", "amount_inr"].sum()), 6457573)
    log = []
    clean_data.clean_recharges(raw_r, subs, log)
    check("amounts rebuilt from monthly_recharge_inr", dict(log)["recharges: amount_inr text rebuilt from subscriber monthly_recharge_inr"], 364)

    section("Part A: database and queries")
    with sqlite3.connect(DB_PATH) as con:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    check("tables in tataplay.db", sorted(tables), ["plans", "recharges", "subscribers"])
    res = store_and_query.run_queries()
    q1 = res["q1_revenue_by_plan"].set_index("plan_name")
    for plan, total, avg, n in (("Premium", 1471199, 860.35, 339), ("Standard", 1323622, 492.60, 559),
                                ("Standard HD", 1283471, 645.61, 407), ("Premium Plus", 1262398, 1075.30, 228),
                                ("Basic", 782554, 326.61, 493), ("Basic Lite", 334329, 224.83, 298)):
        check(f"Q1 {plan} sum / avg / subscribers",
              (int(q1.loc[plan, "total_revenue_inr"]), float(q1.loc[plan, "avg_recharge_inr"]), int(q1.loc[plan, "subscribers"])),
              (total, avg, n))
    check("Q1 ordered by revenue", res["q1_revenue_by_plan"]["plan_name"].tolist()[0], "Premium")
    q2 = res["q2_never_recharged"]
    check("Q2 never-recharged subscribers", len(q2), 76)
    check("Q2 of which tenure_months = 0", int((q2["tenure_months"] == 0).sum()), 68)
    q3 = res["q3_rank_within_city"]
    check("Q3 RANK()=1 per city", q3[q3["rnk"] == 1].groupby("city").size().to_dict(),
          {"Bengaluru": 10, "Chennai": 10, "Delhi": 5, "Hyderabad": 5, "Kolkata": 2, "Mumbai": 6, "Pune": 4})
    check("Q3 ROW_NUMBER()=1 per city", sorted(q3[q3["row_num"] == 1].groupby("city").size().unique().tolist()), [1])
    kol = q3[q3["city"] == "Kolkata"].head(4)
    check("Q3 Kolkata first four rows",
          [(r.subscriber_id, int(r.total_inr), int(r.rnk), int(r.dense_rnk), int(r.row_num)) for r in kol.itertuples()],
          [("TP00074", 6876, 1, 1, 1), ("TP00917", 6876, 1, 1, 2), ("TP00143", 6582, 3, 2, 3), ("TP01355", 6582, 3, 2, 4)])
    q4 = res["q4_running_total_tp00010"]
    check("Q4 rows for TP00010", len(q4), 5)
    check("Q4 running total ends at", int(q4["running_total_inr"].iloc[-1]), 2490)


# --------------------------------------------------------------------------------------------- Part B
def part_b(fast):
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    from sklearn.tree import DecisionTreeClassifier
    from features import FEATURES, TARGET
    from part_b import baselines, leakage
    from part_b.dataset import load_splits, load_table
    from part_b.preprocess import make_preprocessor
    from features import NUMERIC_FEATURES

    section("Part B: table, split, leakage")
    table = load_table()
    train, val, test = load_splits()
    check("class balance (churners of 2,400)", int(table[TARGET].sum()), 514)
    check("recency_days missing", int(table["recency_days"].isna().sum()), 76)
    check("split sizes train / val / test", (len(train), len(val), len(test)), (1440, 480, 480))
    check("churners train / val / test", tuple(int(d[TARGET].sum()) for d in (train, val, test)), (308, 103, 103))
    acc, f1 = leakage.score(["next_cycle_recharge_inr"], ["closure_request_logged"])
    check("leakage: accuracy with the two columns", acc, 0.983, 0.03)
    check("leakage: churn F1 with the two columns", f1, 0.961, 0.03)
    acc, f1 = leakage.score([], [])
    check("leakage: accuracy without", acc, 0.82, 0.03)
    check("leakage: churn F1 without", f1, 0.51, 0.03)

    section("Part B: preprocessing")
    pre = make_preprocessor().fit(train[FEATURES])
    out = pre.transform(train[FEATURES])
    out = out.toarray() if hasattr(out, "toarray") else out
    num = pre.named_transformers_["num"]
    check("output columns", out.shape[1], 31)
    check("learned median age", float(num["impute"].statistics_[NUMERIC_FEATURES.index("age")]), 38.0)
    check("scaler mean tenure", float(num["scale"].mean_[NUMERIC_FEATURES.index("tenure_months")]), 22.65, 0.01)
    check("full-data mean tenure", float(table["tenure_months"].mean()), 22.46, 0.01)
    check("missing after transform", int(np.isnan(out).sum()), 0)

    section("Part B: baselines and overfitting (validation set)")
    X_tr, y_tr, X_va, y_va = train[FEATURES], train[TARGET], val[FEATURES], val[TARGET]
    pred = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr).predict(X_va)
    check("majority baseline accuracy", float(accuracy_score(y_va, pred)), 0.785, 0.03)
    check("majority baseline churn F1", float(f1_score(y_va, pred, zero_division=0)), 0.0, 0.0)
    pred = baselines.pipeline(LogisticRegression(max_iter=1000)).fit(X_tr, y_tr).predict(X_va)
    for label, fn, ref in (("accuracy", accuracy_score, 0.833), ("precision", precision_score, 0.646),
                           ("recall", recall_score, 0.495), ("F1", f1_score, 0.560)):
        check(f"logistic regression {label}", float(fn(y_va, pred)), ref, 0.03)
    for name, clf, f1_ref in (("decision tree", DecisionTreeClassifier(random_state=42), 0.46),
                              ("random forest", RandomForestClassifier(n_estimators=100, random_state=42), 0.51)):
        model = baselines.pipeline(clf).fit(X_tr, y_tr)
        check(f"{name} training accuracy", float(accuracy_score(y_tr, model.predict(X_tr))), 1.0, 0.03)
        check(f"{name} validation F1", float(f1_score(y_va, model.predict(X_va))), f1_ref, 0.03)
    sweep = {}
    for depth in range(1, 11):
        m = baselines.pipeline(DecisionTreeClassifier(max_depth=depth, random_state=42)).fit(X_tr, y_tr)
        sweep[depth] = (accuracy_score(y_tr, m.predict(X_tr)), f1_score(y_va, m.predict(X_va)))
    check("depth 1 training accuracy", float(sweep[1][0]), 0.815, 0.03)
    check("depth 10 training accuracy", float(sweep[10][0]), 0.957, 0.03)
    best_depth = max(sweep, key=lambda d: sweep[d][1])
    check("best-F1 depth within 5..7", 5 <= best_depth <= 7, True)
    check("best validation F1 about 0.545", float(sweep[best_depth][1]), 0.545, 0.03)
    check("depth 10 validation F1 about 0.44", float(sweep[10][1]), 0.44, 0.03)

    section("Part B: saved model and test scores")
    need([OUTPUT_DIR / "churn_model.joblib", OUTPUT_DIR / "test_scores.csv"])
    scores = pd.read_csv(OUTPUT_DIR / "test_scores.csv")
    check("test_scores columns", list(scores.columns), ["subscriber_id", "churn_probability", "churned"])
    check("test_scores rows", len(scores), 480)
    model = joblib.load(OUTPUT_DIR / "churn_model.joblib")
    proba = model.predict_proba(test[FEATURES])[:, 1]
    check("reloaded model reproduces test_scores.csv", bool(np.allclose(proba, scores["churn_probability"], atol=1e-12)), True)
    check("test_scores subscriber order and labels match the test split",
          bool((scores["subscriber_id"].to_numpy() == test["subscriber_id"].to_numpy()).all()
               and (scores["churned"].to_numpy() == test[TARGET].to_numpy()).all()), True)

    if fast:
        print("SKIP  grid searches, thresholds, importances (--fast)")
        return
    from part_b.threshold import select_model
    from part_b.tune import LR_GRID, RF_GRID
    section("Part B: tuning, thresholds, selection (re-fits both grids, about 10 s)")
    res = select_model()
    rf, lr = res["searches"]["random forest"], res["searches"]["logistic regression"]
    check("random forest grid combinations / fits", (len(rf.cv_results_["params"]), len(rf.cv_results_["params"]) * rf.n_splits_), (45, 225))
    check("logistic regression combinations", len(lr.cv_results_["params"]), len(LR_GRID["clf__C"]))
    check("logistic regression best CV F1", float(lr.best_score_), 0.507, 0.03)
    check("random forest best CV F1", float(rf.best_score_), 0.434, 0.03)
    check("random forest CV F1 more variable than logistic regression",
          float(rf.cv_results_["std_test_score"][rf.best_index_]) > float(lr.cv_results_["std_test_score"][lr.best_index_]), True)
    check("random forest threshold", res["chosen"]["random forest"][0], 0.30, 0.10)
    check("logistic regression threshold", res["chosen"]["logistic regression"][0], 0.20, 0.10)
    check("random forest validation cost", res["chosen"]["random forest"][1], 51900, 5000)
    check("logistic regression validation cost", res["chosen"]["logistic regression"][1], 56400, 5000)
    for name, ref in (("random forest", (311, 66, 29, 74, 54600)), ("logistic regression", (275, 102, 17, 86, 51000))):
        r = res["test_results"][name]
        for key, value in zip(("tn", "fp", "fn", "tp", "cost"), ref):
            check(f"test {name} {key}", r[key], value, 0.15, rel=True)
    sel = res["test_results"][res["selected"]]
    no_action = 1200 * int(test[TARGET].sum())
    check("no-action cost", no_action, 123600)
    check("offer-everybody cost", 300 * int((1 - test[TARGET]).sum()), 113100)
    check("selected model cost <= 60% of no-action", sel["cost"] <= 0.6 * no_action, True)
    check("selected model recall >= 0.55", sel["recall"] >= 0.55, True)
    check("selected model F1 >= 0.50", sel["f1"] >= 0.50, True)
    imp = pd.Series(rf.best_estimator_.named_steps["clf"].feature_importances_,
                    index=rf.best_estimator_.named_steps["pre"].get_feature_names_out()).sort_values(ascending=False)
    check("most important feature", imp.index[0], "num__support_calls_90d")
    check("support_calls_90d importance", float(imp.iloc[0]), 0.20, 0.03)
    check("recency_days importance", float(imp["num__recency_days"]), 0.09, 0.03)
    check("tenure_months importance", float(imp["num__tenure_months"]), 0.08, 0.03)
    coef = pd.Series(lr.best_estimator_.named_steps["clf"].coef_[0],
                     index=lr.best_estimator_.named_steps["pre"].get_feature_names_out())
    check("LR coefficient support_calls_90d (about +1.07)", float(coef["num__support_calls_90d"]), 1.07, 0.15)
    check("LR coefficient tenure_months (about -0.51)", float(coef["num__tenure_months"]), -0.51, 0.15)
    check("LR coefficient n_failed_6m positive (about +0.21)", float(coef["num__n_failed_6m"]), 0.21, 0.15)


# --------------------------------------------------------------------------------------------- Part C
def part_c():
    from part_c import cluster, segments, spend_model
    section("Part C: K-means")
    sweep = cluster.sweep().set_index("K")
    reference = {2: (3728.2, 0.420), 3: (2813.0, 0.346), 4: (2193.9, 0.340), 5: (1781.1, 0.343),
                 6: (1502.5, 0.344), 7: (1292.8, 0.364), 8: (1191.4, 0.336)}
    for k, (inertia, sil) in reference.items():
        check(f"K={k} inertia", float(sweep.loc[k, "inertia"]), inertia, 0.05, rel=True)
        check(f"K={k} silhouette", float(sweep.loc[k, "silhouette"]), sil, 0.03)
    check("K=8 inertia lower than K=2", float(sweep.loc[8, "inertia"]) < float(sweep.loc[2, "inertia"]), True)
    check("K=2 has the best silhouette", int(sweep["silhouette"].idxmax()), 2)

    section("Part C: segments")
    need([OUTPUT_DIR / "segments.csv", OUTPUT_DIR / "retention_priority.csv"])
    subs = cluster.load_subscribers()
    scaler, km, _ = cluster.fit_kmeans(cluster.CHOSEN_K, subs)
    profile = segments.profile_segments(subs, km.labels_)
    names = segments.name_segments(profile)
    by_name = profile.rename(index=names)
    check("segment sizes", sorted(profile["size"].tolist()), [480, 543, 593, 784])
    check("At-Risk size", int(by_name.loc["At-Risk", "size"]), 784, 0.05, rel=True)
    check("At-Risk mean tenure", float(by_name.loc["At-Risk", "mean_tenure_months"]), 6.3, 0.5)
    check("At-Risk churn rate", float(by_name.loc["At-Risk", "churn_rate"]), 0.33, 0.03)
    check("Premium mean monthly recharge", float(by_name.loc["Premium", "mean_monthly_recharge_inr"]), 942, 0.05, rel=True)
    check("Premium churn rate", float(by_name.loc["Premium", "churn_rate"]), 0.11, 0.03)
    dist = segments.assign_by_hand(scaler, km, segments.NEW_SUBSCRIBER)
    order = np.argsort(dist)
    check("new subscriber nearest segment", names[int(order[0])], "At-Risk")
    check("new subscriber nearest distance", float(dist[order[0]]), 0.15, 0.05)
    check("new subscriber next-nearest distance", float(dist[order[1]]), 1.7, 0.2)
    pred = int(km.predict(scaler.transform(pd.DataFrame([segments.NEW_SUBSCRIBER])[cluster.CLUSTER_FEATURES]))[0])
    check("kmeans.predict agrees with the hand assignment", pred, int(order[0]))
    seg = pd.read_csv(OUTPUT_DIR / "segments.csv")
    check("segments.csv columns", list(seg.columns), ["subscriber_id", "segment_id", "segment_name"])
    check("segments.csv rows", len(seg), 2400)
    check("segments.csv matches the fitted model", bool((seg["segment_id"].to_numpy() == km.labels_).all()), True)

    section("Part C: collinearity and spend model")
    corr = subs[spend_model.VIEWING].corr()
    pairs = {(a, b): round(float(corr.loc[a, b]), 3) for i, a in enumerate(spend_model.VIEWING)
             for b in spend_model.VIEWING[i + 1:] if abs(corr.loc[a, b]) > 0.9}
    check("pairs with |r| > 0.9", len(pairs), 5)
    check("hours - HD correlation", float(corr.loc["hours_watched_per_week", "hd_hours_per_week"]), 0.979, 0.01)
    check("hours - sports correlation", float(corr.loc["hours_watched_per_week", "sports_hours_per_week"]), 0.947, 0.01)
    check("sports - channels below the line", abs(float(corr.loc["sports_hours_per_week", "channels_watched"])) < 0.9, True)
    X_train, X_test, y_train, y_test = spend_model.spend_split()
    check("spend split train / test", (len(X_train), len(X_test)), (1508, 378))
    models = spend_model.fit_spend_models(X_train, y_train)
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    for name, (model, _) in models.items():
        p = model.predict(X_test)
        check(f"{name} test R2", float(r2_score(y_test, p)), 0.993, 0.01)
        check(f"{name} test MAE", float(mean_absolute_error(y_test, p)), 20, 3)
        check(f"{name} test RMSE", float(mean_squared_error(y_test, p) ** 0.5), 25, 3)
    check("Ridge best alpha", models["ridge"][0].named_steps["model"].alpha, 0.01)
    check("Lasso best alpha", models["lasso"][0].named_steps["model"].alpha, 0.1)
    coefs = pd.Series(models["lasso"][0].named_steps["model"].coef_, index=spend_model.SPEND_FEATURES)
    check("Lasso exact zeros", sorted(coefs.index[coefs == 0].tolist()),
          ["channels_watched", "hours_watched_per_week", "tenure_months"])
    j = spend_model.SPEND_FEATURES.index("hours_watched_per_week")
    lin, ridge = [], []
    for k in range(5):
        sub = X_train.sample(frac=0.8, random_state=k)
        y_sub = y_train.loc[sub.index]
        lin.append(spend_model.pipe(spend_model.LinearRegression()).fit(sub, y_sub).named_steps["model"].coef_[j])
        ridge.append(spend_model.pipe(spend_model.Ridge(alpha=30)).fit(sub, y_sub).named_steps["model"].coef_[j])
    check("stability: linear regression std (ddof=0)", float(np.std(lin)), 1.95, 0.3)
    check("stability: Ridge std (ddof=0)", float(np.std(ridge)), 0.90, 0.15)
    check("Ridge clearly more stable than linear", float(np.std(ridge)) < 0.7 * float(np.std(lin)), True)

    section("Part C: retention priority list")
    top = pd.read_csv(OUTPUT_DIR / "retention_priority.csv")
    check("retention_priority columns", list(top.columns),
          ["subscriber_id", "churn_probability", "predicted_next_recharge_inr", "revenue_at_risk_inr", "segment_name", "churned"])
    check("retention_priority rows", len(top), 15)
    check("churned among the 15 (at least 9; reference 12)", int(top["churned"].sum()) >= 9, True)
    check("churned among the 15 with the reference model", int(top["churned"].sum()), 12)
    check("sorted by revenue at risk", bool(top["revenue_at_risk_inr"].is_monotonic_decreasing), True)
    check("revenue_at_risk = probability x predicted recharge",
          bool(np.allclose(top["revenue_at_risk_inr"], top["churn_probability"] * top["predicted_next_recharge_inr"])), True)
    scores = pd.read_csv(OUTPUT_DIR / "test_scores.csv")
    check("all 15 are test-set subscribers", bool(top["subscriber_id"].isin(scores["subscriber_id"]).all()), True)


# --------------------------------------------------------------------------------------------- Part D
def part_d(fast):
    import llm_client
    import mock_llm
    from part_d import classify_tickets, eval_rag, extract_tickets, rag
    import copilot

    section("Part D: client behaviour")
    msg = lambda t: [{"role": "user", "content": t}]  # noqa: E731

    def status(**kw):
        mock_llm.reset()
        try:
            llm_client.call_llm(msg("hello"), **kw)
        except llm_client.LLMError as err:
            return err.status_code
        return 200

    check("no Authorization header", status(headers={"Content-Type": "application/json"}), 401)
    check("wrong URL", status(url="https://example.invalid/x"), 404)
    mock_llm.reset()
    llm_client.call_llm(msg("Tell me about your weekend plans please"), max_tokens=3)
    check("max_tokens=3 finish_reason", llm_client.LAST_CALL["finish_reason"], "length")
    mock_llm.reset()
    check("no memory", llm_client.call_llm(msg("What is my name?")), "I do not know your name.")
    mock_llm.reset()
    check("memory through messages", llm_client.call_llm(
        msg("My name is Asha.") + [{"role": "assistant", "content": "Nice to meet you, Asha."}] + msg("What is my name?")),
        "Your name is Asha.")
    mock_llm.reset()
    llm_client.reset_stats()
    for i in range(30):
        llm_client.call_llm(msg(f"Hello {i}"))
    check("30 calls: rate-limited responses recovered", llm_client.STATS["rate_limited_recovered"], 3)
    check("30 calls: calls to post", mock_llm._state["calls"], 33)
    check("source contains no API key", "sk-or-" not in (ROOT / "llm_client.py").read_text(), True)

    section("Part D: ticket classification")
    tickets = pd.read_csv(RAW_DIR / "tickets.csv")
    tickets = tickets[tickets["text"].str.strip() != "..."].reset_index(drop=True)
    examples = pd.read_csv(RAW_DIR / "few_shot_examples.csv")
    chain = classify_tickets.build_chain()
    prompts = {"weak": classify_tickets.WEAK, "zero_shot": classify_tickets.STRONG,
               "few_shot": classify_tickets.few_shot_prompt(examples)}
    expected = {"weak": (0, 0), "zero_shot": (146, 123), "few_shot": (146, 142)}
    check("readable tickets", len(tickets), 146)
    for name, system_prompt in prompts.items():
        out, recovered = classify_tickets.classify_all(chain, system_prompt, tickets["text"])
        valid = sum(o.strip() in classify_tickets.LABELS for o in out)
        correct = sum(o.strip() == t for o, t in zip(out, tickets["true_category"]))
        check(f"{name}: valid labels / correct", (valid, correct), expected[name])
        check(f"{name}: rate-limited calls recovered", recovered, 18)
    cls = pd.read_csv(OUTPUT_DIR / "ticket_classification.csv")
    check("ticket_classification columns", list(cls.columns), ["ticket_id", "true_category", "zero_shot", "few_shot"])
    check("ticket_classification rows", len(cls), 146)
    wrong = cls[cls["few_shot"] != cls["true_category"]]
    check("few-shot wrong tickets", len(wrong), 4)

    section("Part D: structured extraction")
    all_tickets = pd.read_csv(RAW_DIR / "tickets.csv")
    mock_llm.reset()
    llm_client.reset_stats()
    status_count, failures, records = Counter(), Counter(), []
    for row in all_tickets.itertuples():
        st, _, record, failure = extract_tickets.extract_ticket(row.text)
        status_count[st] += 1
        if failure:
            failures[failure] += 1
        if record:
            records.append(record)
    check("outcomes valid / after retry / manual_review",
          (status_count["valid"], status_count["valid_after_retry"], status_count["manual_review"]), (118, 28, 4))
    check("first-attempt failures", sum(failures.values()), 32)
    check("first-attempt: not valid JSON", failures["not valid JSON"], 16)
    check("first-attempt: urgency 7", failures["schema: urgency invalid"], 6)
    check("first-attempt: category outside list", failures["schema: category invalid"], 10)
    check("rate-limited responses recovered", llm_client.STATS["rate_limited_recovered"], 23)
    check("valid records with wants_refund", sum(r.wants_refund for r in records), 31)
    check("valid records with null subscriber_id", sum(r.subscriber_id is None for r in records), 75)
    lines = [json.loads(line) for line in (OUTPUT_DIR / "ticket_extractions.jsonl").read_text().splitlines()]
    check("ticket_extractions.jsonl lines in file order", [l["ticket_id"] for l in lines], all_tickets["ticket_id"].tolist())
    check("jsonl statuses match the rerun", Counter(l["status"] for l in lines), status_count)
    check("manual_review records are null", all(l["record"] is None for l in lines if l["status"] == "manual_review"), True)

    section("Part D: retrieval (chunking, evaluation file)")
    rows = rag.policy_chunks()
    check("chunks at 400/60", len(rows), 13)
    check("chunks per file", dict(sorted(Counter(r[0] for r in rows).items())),
          {"cancellation_policy.txt": 2, "plan_change_policy.txt": 3, "recharge_and_refund_policy.txt": 3,
           "retention_offers_policy.txt": 3, "technical_support_policy.txt": 2})
    check("chunks at 200/30", len(rag.policy_chunks(200, 30)), 25)
    check("chunk starts", [len(c) for c in rag.chunk_text("x" * 1000)], [400, 400, 320])
    ev = pd.read_csv(OUTPUT_DIR / "rag_eval.csv", keep_default_na=False)
    check("rag_eval columns", list(ev.columns), ["question", "expected_file", "top1_source", "top1_similarity",
                                                 "hit_at_3", "grounded_answer", "ungrounded_answer"])
    check("rag_eval rows", len(ev), 16)
    ans, unans = ev[ev["expected_file"] != ""], ev[ev["expected_file"] == ""]
    check("answerable top-3 file hits", int((ans["hit_at_3"].astype(str) == "True").sum()), 12)
    check("answerable top-1 file correct", int((ans["top1_source"] == ans["expected_file"]).sum()), 12)
    check("answerable top-1 similarity min", float(ans["top1_similarity"].min()), 0.334, 0.05)
    check("answerable top-1 similarity max", float(ans["top1_similarity"].max()), 0.637, 0.05)
    for got, ref in zip(sorted(unans["top1_similarity"].astype(float)), sorted([0.069, -0.047, 0.295, 0.304])):
        check("unanswerable top-1 similarity", float(got), ref, 0.05)
    kw = sum(eval_rag.keyword_baseline(q) == e for q, e in zip(ans["question"], ans["expected_file"]))
    check("keyword baseline top-1 correct", kw, 9, 1)
    check("rejection threshold about 0.32", rag.SIMILARITY_THRESHOLD, 0.32, 0.05)
    check("threshold sits between the two ranges",
          float(unans["top1_similarity"].astype(float).max()) < rag.SIMILARITY_THRESHOLD < float(ans["top1_similarity"].min()), True)
    contains = sum(eval_rag.norm(f) in eval_rag.norm(a) for a, f in zip(ans["grounded_answer"], rag_facts(ans)))
    check("grounded answers containing the fact", contains, 12)
    check("unanswerable get the fallback", int((unans["grounded_answer"] == rag.FALLBACK).sum()), 4)
    check("ungrounded prompt: one invented answer", ev["ungrounded_answer"].nunique(), 1)

    if fast:
        print("SKIP  embedding-model checks and chunk-size comparison (--fast)")
    else:
        section("Part D: chunk size 200/30 (needs the cached embedding model)")
        try:
            rag.embedding_function()
            eval_df = pd.read_csv(RAW_DIR / "policy_eval.csv", keep_default_na=False).replace("", pd.NA)
            for size, overlap, top3_ref, answer_ref in ((400, 60, 12, 12), (200, 30, 11, 8)):
                n, top3, in_answer, _ = eval_rag.chunk_size_report(eval_df, rag.SIMILARITY_THRESHOLD, size, overlap)
                check(f"{size}/{overlap}: chunks", n, 13 if size == 400 else 25)
                check(f"{size}/{overlap}: fact in top-3 chunks", top3, top3_ref, 1)
                check(f"{size}/{overlap}: grounded answers containing the fact", in_answer, answer_ref)
        except Exception as err:  # model not downloaded / no network
            print(f"SKIP  embedding model unavailable ({type(err).__name__}); run with the model cached")

    section("Part D: retention briefs")
    need([OUTPUT_DIR / "retention_briefs.jsonl"])
    briefs = [json.loads(line) for line in (OUTPUT_DIR / "retention_briefs.jsonl").read_text().splitlines()]
    priority = pd.read_csv(OUTPUT_DIR / "retention_priority.csv")
    policy_files = {p.name for p in POLICY_DIR.glob("*.txt")}
    check("briefs", len(briefs), 15)
    check("brief subscribers equal the priority list", [b["subscriber_id"] for b in briefs], priority["subscriber_id"].tolist())
    check("all briefs valid", Counter(b["status"] for b in briefs), Counter({"valid": 15}))
    check("subscriber_id and risk_band equal the ones sent",
          all(b["brief"]["subscriber_id"] == b["facts"]["subscriber_id"] and b["brief"]["risk_band"] == b["facts"]["risk_band"]
              for b in briefs), True)
    check("policy_source is retention_offers_policy.txt for every brief",
          {b["brief"]["policy_source"] for b in briefs}, {"retention_offers_policy.txt"})
    check("policy_source is a real policy file", {b["brief"]["policy_source"] for b in briefs} <= policy_files, True)
    check("risk bands follow the 0.40 / 0.20 cut-offs",
          all(b["facts"]["risk_band"] == copilot.risk_band(b["facts"]["churn_probability"]) for b in briefs), True)
    check("every action follows the policy rule",
          all(b["brief"]["recommended_action"] == copilot.expected_action(b["facts"]) for b in briefs), True)
    check("tenure and failed recharges are integers",
          all(isinstance(b["facts"]["tenure_months"], int) and isinstance(b["facts"]["failed_recharges_6m"], int)
              for b in briefs), True)
    check("risk bands (reference build)", dict(Counter(b["brief"]["risk_band"] for b in briefs)), {"High": 13, "Medium": 2})
    check("actions (reference build)", sorted(Counter(b["brief"]["recommended_action"] for b in briefs).values()), [2, 4, 4, 5])


def rag_facts(ans):
    """Expected facts for the answerable questions, in the same order as the rag_eval rows."""
    facts = pd.read_csv(RAW_DIR / "policy_eval.csv", keep_default_na=False).set_index("question")["expected_fact"]
    return [facts[q] for q in ans["question"]]


# ------------------------------------------------------------------------------------------------ main
def main(argv):
    fast = "--fast" in argv
    wanted = {a.upper() for a in argv if a.upper() in {"A", "B", "C", "D"}} or {"A", "B", "C", "D"}
    need([RAW_DIR / "subscribers.csv", POLICY_DIR / "cancellation_policy.txt"])
    supplied_files()
    if "A" in wanted:
        part_a()
    if "B" in wanted:
        part_b(fast)
    if "C" in wanted:
        part_c()
    if "D" in wanted:
        part_d(fast)
    failed = [name for ok, name in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)} of {len(RESULTS)} checks passed")
    if failed:
        print("FAILED:\n  " + "\n  ".join(failed))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main(sys.argv[1:])
