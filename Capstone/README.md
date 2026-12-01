# Tata Play Subscriber Retention & Support Copilot

## Overview

This repository is the Tata Play Subscriber Retention & Support Copilot, built in four connected Parts. Part A
audits and cleans the raw exports and stores them in SQLite (`data/tataplay.db`). Part B predicts which subscribers
cancel in April 2026, with a leakage-free pipeline and an alert threshold chosen by cost. Part C groups subscribers into
segments, predicts next-cycle spend, and ranks the 15 subscribers with the most revenue at risk. Part D is the
language-model side: a ticket classifier, validated ticket extraction, a policy question-answering assistant grounded in
the company's policy documents, and a retention-brief writer that combines the database, the saved model, the segments
and the policy retrieval.

All data is synthetic and fictional (produced by `generate_data.py`); all monetary values are in Indian Rupees (INR).
Every language-model call goes through the offline `mock_llm.py`, so no key, account, network or money is needed
(the one exception is a one-time download of the embedding model, see Reproduce).

Versions used (the brief's reference versions): Python 3.12, pandas 3.1.1, numpy 2.4.6, scikit-learn 1.9.1,
pydantic 2.14.4, langchain-core 1.8.4, chromadb 1.5.9, sentence-transformers 6.3.0, joblib 1.6.0. Embedding function:
`SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")`.

Layout: `generate_data.py` and `mock_llm.py` (supplied, unmodified), `config.py` (paths and constants), `features.py`
(feature builder shared by Part B and the Copilot), `llm_client.py`, `copilot.py`, `sql/queries.sql`, and one package
per Part (`part_a/`, `part_b/`, `part_c/`, `part_d/`) whose scripts are run as modules from the repository root.

## Reproduce

Run from the repository root, in order. The first time Part D loads the embedding model it downloads it once (about
90 MB, no key or account); this needs an internet connection and is cached afterwards. If PyTorch cannot be installed
on your machine, set `EMBEDDING=onnx` before the Part D commands to use Chroma's built-in `ONNXMiniLM_L6_V2` instead
(the same model without PyTorch; this path is provided but was not exercised in my run).

1. `python3.12 -m venv .venv`
2. `source .venv/bin/activate`
3. `pip install -r requirements.txt`
4. `python generate_data.py` — last line printed: `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`
5. `python -m part_a.audit_raw` — Part A
6. `python -m part_a.clean_data`
7. `python -m part_a.store_and_query`
8. `python -m part_b.dataset` — Part B
9. `python -m part_b.leakage`
10. `python -m part_b.preprocess`
11. `python -m part_b.baselines`
12. `python -m part_b.tune`
13. `python -m part_b.threshold`
14. `python -m part_b.persist` — writes `outputs/churn_model.joblib` and `outputs/test_scores.csv`
15. `python -m part_c.cluster` — Part C
16. `python -m part_c.segments`
17. `python -m part_c.spend_model`
18. `python -m part_c.revenue_at_risk` — needs `outputs/test_scores.csv` from Part B
19. `python -m part_d.demo_client` — Part D
20. `python -m part_d.classify_tickets`
21. `python -m part_d.extract_tickets`
22. `python -m part_d.eval_rag`
23. `python copilot.py` — the last script; writes `outputs/retention_briefs.jsonl`

Each script prints the numbers reported below. All randomness uses seed 42; reruns give identical output files.

Optional interactive demo after step 23: `python ask.py` opens a prompt where you can ask policy questions, or type
`/ticket <text>` to classify and extract a support ticket and `/brief TP01015` for a retention brief; it uses the same
offline mock and the same code as Part D (`python ask.py "your question"` answers one question and exits).

Optional self-check after step 23: `python check_references.py` compares the generated files and recomputed numbers with
the brief's reference checkpoints (using the brief's stated tolerances) and prints PASS or FAIL for each of 228 checks;
`--fast` skips the grid search and embedding-model checks, and `A`, `B`, `C` or `D` limits it to one Part.

Real endpoint (optional, never used in grading, nothing in this brief depends on it): `LLM_MODE=live` makes
`llm_client.call_llm` use `requests.post` against the real OpenRouter URL with the key read from the environment
variable `OPENROUTER_API_KEY` and the free model `nvidia/nemotron-3.5-lightning`. Keep the key in a `.env` file that is
listed in `.gitignore` (it is never committed) and load it into your shell yourself, for example
`set -a; source .env; set +a`. The default is the offline mock.

## Part A — Data Foundation: Audit, Clean, Store, Query

Scripts: `part_a/audit_raw.py`, `part_a/clean_data.py`, `part_a/store_and_query.py`, `sql/queries.sql`.
Environment: Python 3.12, pandas 3.1.1, numpy 2.4.6, scikit-learn 1.9.1, joblib 1.6.0 (the brief's reference versions).
`generate_data.py` prints `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`.

### Raw audit (task 2)

Shapes: `subscribers.csv` 2,415 x 17; `recharges.csv` 13,055 x 6. Columns not listed have 0 missing values.

| table | column | dtype (as read) | missing | missing % |
|---|---|---|---|---|
| subscribers | age | float64 | 99 | 4.10 |
| subscribers | payment_mode | str | 116 | 4.80 |
| subscribers | next_cycle_recharge_inr | float64 | 516 | 21.37 |
| recharges | all six columns | str (`amount_inr` and `recharge_date` are text) | 0 | 0.00 |

Subscriber dtypes: int64 for `tenure_months`, `add_on_count`, `monthly_recharge_inr`, `channels_watched`,
`support_calls_90d`, `churned`; float64 for `age`, the three viewing-hours columns, `next_cycle_recharge_inr`;
text for the rest.

| figure | value |
|---|---|
| subscribers: rows / exact duplicate rows / distinct `subscriber_id` | 2,415 / 15 / 2,400 |
| blank `age` / `age` outside 10–100 / blank `payment_mode` | 99 / 6 / 116 |
| distinct raw `city` / `auto_renew` spellings | 22 / 6 |
| blank `next_cycle_recharge_inr` | 516 |
| recharges: rows / exact duplicate rows / distinct `recharge_id` | 13,055 / 60 / 12,995 |
| `amount_inr` values that are not plain numbers | 366 |
| distinct raw `status` spellings | 6 |
| recharge rows whose `subscriber_id` is not in `subscribers.csv` | 10 |

### Cleaning (tasks 3 and 4)

| rule | values / rows changed |
|---|---|
| subscribers: drop exact duplicate rows | 15 rows (2,400 remain) |
| subscribers: trim, ignore case, map spellings to the seven cities (Bangalore→Bengaluru, Bombay→Mumbai, Madras→Chennai, Calcutta→Kolkata, New Delhi→Delhi, Hyd→Hyderabad) | 892 values |
| subscribers: `auto_renew` Y/yes/Yes → Yes, N/no/No → No | 695 values |
| subscribers: `age` outside 10–100 set to missing | 6 values |
| recharges: drop exact duplicate rows | 60 rows |
| recharges: drop rows whose subscriber does not exist | 10 rows (12,985 remain) |
| recharges: lower-case `status` | 5,099 values |
| recharges: `amount_inr` to number; text such as `INR 498` rebuilt from the subscriber's `monthly_recharge_inr` | 364 values |
| recharges: `recharge_date` parsed as a date (saved as ISO `YYYY-MM-DD`) | all rows |
| plans: copied unchanged | 6 rows |

Results: cities Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156;
`auto_renew` No 1,355 / Yes 1,045; 104 missing `age` and 114 missing `payment_mode`; 514 churned subscribers (21.42%);
recharge `status` success 11,442, failed 1,422, pending 121; total successful recharge amount INR 6,457,573.

The 366 non-numeric amounts in the audit are 364 after cleaning because two of them sat on exact duplicate rows
that were dropped first.

**No missing value was filled in Part A.** The blanks in `age` (104) and `payment_mode` (114) stay blank in
`data/clean/subscribers.csv`, and so does `next_cycle_recharge_inr`. Imputation belongs inside the Part B pipeline, fit
on training rows only, so that no validation or test row can influence a statistic used to fill another row.

### Store and query (task 5)

`part_a/store_and_query.py` writes the three clean tables to `data/tataplay.db` and runs the four queries in
`sql/queries.sql` from Python (successful recharges only).

**Q1 — revenue by plan** (INNER JOIN of recharges, subscribers, plans):

| plan_name | SUM(amount_inr) | AVG(amount_inr) | distinct subscribers |
|---|---|---|---|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

Confirmed with a pandas `groupby`: Premium sums to 1,471,199 with mean 860.35.

**Q2 — subscribers who never successfully recharged** (LEFT JOIN, recharge key IS NULL): 76 subscribers, 68 of them
with `tenure_months = 0`. An INNER JOIN would silently hide these 76 because it keeps only subscribers that have at
least one matching successful recharge, so a subscriber with none produces no row at all instead of a row with NULLs.
The `status = 'success'` test is in the `ON` clause, not `WHERE`, because in `WHERE` it would also remove the NULL rows.

**Q3 — ranking within a city** (total successful recharge amount per subscriber, then `RANK()`, `DENSE_RANK()`,
`ROW_NUMBER()` side by side over `PARTITION BY city ORDER BY total DESC`, `ROW_NUMBER` ties broken by `subscriber_id`):

| city | subscribers with RANK() = 1 |
|---|---|
| Bengaluru | 10 |
| Chennai | 10 |
| Delhi | 5 |
| Hyderabad | 5 |
| Kolkata | 2 |
| Mumbai | 6 |
| Pune | 4 |

`ROW_NUMBER() = 1` is exactly 1 per city. Kolkata's first four rows:

| subscriber_id | total INR | RANK | DENSE_RANK | ROW_NUMBER |
|---|---|---|---|---|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

For "the top spender per city" use `ROW_NUMBER() = 1`: it returns exactly one subscriber per city, whereas `RANK()` and
`DENSE_RANK()` return every tied subscriber (Bengaluru and Chennai would each return 10).

**Q4 — running total for TP00010** (`SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id)`): 5 rows, running
total 498 → 996 → 1,494 → 1,992 → 2,490.

Acceptance: audit figures, cleaned counts and all four query results above match the brief's references exactly.

## Part B — Churn Prediction You Can Trust

Scripts: `features.py` (shared feature builder), `part_b/dataset.py`, `leakage.py`, `preprocess.py`, `baselines.py`,
`tune.py`, `threshold.py`, `persist.py`. Reads `data/clean/subscribers.csv` and `data/clean/recharges.csv`.
Random seed 42 everywhere; two runs of `part_b.persist` produce a byte-identical `outputs/test_scores.csv`.

### Task 1 — Framing

| question | answer |
|---|---|
| What decision does the prediction drive? | Which subscribers get a retention contact or offer before the April 2026 cycle. |
| Who acts and what do they do differently? | The retention desk calls or offers a deal (loyalty discount, free add-on, grace extension) to flagged subscribers instead of waiting for a closure request. |
| What is the exact target column? | `churned` (1 = cancelled in April 2026, else 0) in `subscribers.csv`. |
| Number, category or absent? | Category (binary classification); the label exists for every subscriber. |
| What does a wrong prediction cost? | Missing a subscriber who leaves: INR 1,200 (lost revenue). Offering a deal to one who would have stayed: INR 300. A miss costs 4x a needless offer, so the alert threshold should sit below 0.5. |

Class balance: 514 of 2,400 subscribers churned (21.42%).

### Task 2 — Modelling table, split, leakage

(a) `features.build_features` joins three recharge features computed from the clean recharges as of 2026-03-31:
`n_success_6m`, `n_failed_6m` (both 0 when a subscriber has no rows) and `recency_days` (missing for the 76
subscribers with no successful recharge). Twelve numeric features: `tenure_months`, `age`, `add_on_count`,
`monthly_recharge_inr`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched`,
`support_calls_90d`, `n_success_6m`, `n_failed_6m`, `recency_days`. Four categorical: `city`, `plan_id`,
`payment_mode`, `auto_renew`.

(b) Split (`train_test_split`, stratified on `churned`, `random_state=42`): 20% test, then 25% of the rest as validation.

| set | rows | churners |
|---|---|---|
| train | 1,440 | 308 |
| validation | 480 | 103 |
| test | 480 | 103 |

The training set is the only data any imputer, scaler, encoder or model is fit on; the validation set is for comparing
models, choosing thresholds and selecting the final model; the test set is touched once, at the end, for the final
unbiased estimate and may not be used to make any choice.

(c) Columns not known at prediction time (per the data dictionary's *Known when* column): `closure_request_logged`
(recorded while the subscriber is leaving, inside the label window) and `next_cycle_recharge_inr` (known only after the
next cycle completes, blank if the subscriber left). Random forest with 100 trees, validation set:

| features | accuracy | churn-class F1 |
|---|---|---|
| with the two leakage columns (`closure_request_logged` categorical, `next_cycle_recharge_inr` numeric, blanks left to the median imputer) | 0.983 | 0.961 |
| without | 0.823 | 0.509 |

The leaky score is not a model you could ship because both columns are consequences of the churn itself: they only
exist after the subscriber has left, so on 31 March, when the prediction is needed, they are not available. The
blanks in `next_cycle_recharge_inr` are literally the label (blank means churned), so the 0.961 measures how well the
model reads the answer, not how well it predicts.

### Task 3 — Preprocessing without leakage

One `ColumnTransformer`: numeric `SimpleImputer(median)` then `StandardScaler`; categorical
`SimpleImputer(most_frequent)` then `OneHotEncoder(handle_unknown="ignore")`. Fit on the training rows only and
placed inside every model `Pipeline`.

| check | value |
|---|---|
| output columns | 31 (12 numeric + 7 city + 6 plan + 4 payment mode + 2 auto-renew) |
| median `age` learned by the imputer | 38.0 |
| mean `tenure_months` learned by the scaler (training rows) | 22.65 |
| mean `tenure_months`, full data (2,400 rows) | 22.46 |
| missing values after transform (train / validation / test) | 0 / 0 / 0 |

The two means differ because the scaler saw only the 1,440 training rows, not the validation and test rows; that
small gap is the proof that nothing from held-out rows leaked into the statistic.

### Task 4 — Baseline, simple models, overfitting

Validation set:

| model | accuracy | precision | recall | churn F1 |
|---|---|---|---|---|
| majority class ("stays") | 0.785 | – | 0 | 0.000 |
| logistic regression (`max_iter=1000`) | 0.833 | 0.646 | 0.495 | 0.560 |

| model | train accuracy | validation churn F1 |
|---|---|---|
| decision tree, unrestricted | 1.000 | 0.459 |
| random forest, default | 1.000 | 0.509 |

Decision-tree `max_depth` sweep:

| max_depth | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| train accuracy | 0.815 | 0.832 | 0.839 | 0.844 | 0.863 | 0.883 | 0.908 | 0.924 | 0.944 | 0.957 |
| validation churn F1 | 0.434 | 0.413 | 0.408 | 0.422 | 0.529 | 0.545 | 0.502 | 0.489 | 0.461 | 0.440 |

Validation F1 is best at depth 6 (0.545) and falls to 0.440 at depth 10 while training accuracy keeps rising, so the
widening gap shows the deeper trees are memorising the training rows (train and validation columns use different
metrics, but the opposite directions are the point). A greedy tree takes the best split it can find at every step and
never stops by itself, so left unrestricted it keeps splitting until each leaf is pure (train accuracy 1.000) and fits
noise that does not repeat on new subscribers.

### Task 5 — Tuning with cross-validation

`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `GridSearchCV(scoring="f1")`, training rows only.

| model | combinations | model fits | best parameters | best mean CV F1 | std |
|---|---|---|---|---|---|
| logistic regression, C in {0.01, 0.1, 1, 10, 100} | 5 | 25 | C = 100 | 0.507 | 0.035 |
| random forest, n_estimators {50, 100, 150} x max_depth {3, 4, 5, 6, 8} x max_features {3, 4, 5} | 45 | 225 | max_depth 8, max_features 5, n_estimators 100 | 0.434 | 0.060 |

Mean CV F1 by C: 0.01 → 0.415; 0.1 → 0.500; 1 → 0.503; 10 → 0.505; 100 → 0.507 (every C of 0.1 or more is within 0.01
of the best). Logistic regression is more consistent across folds (std 0.035 against 0.060); that matters because a
fold-to-fold swing of 0.06 means the score we would get on new subscribers is much less predictable, so the retention
desk could not plan around it.

### Task 6 — Alert threshold by cost, then one test evaluation

For each tuned model, validation probabilities from `predict_proba`, every threshold from 0.10 to 0.90 in steps of 0.05
(alert when probability >= threshold), cost = 1,200 x missed churners + 300 x needless offers. The cheapest threshold
on **my own validation curve** is used (a tie goes to the lower threshold).

| model | chosen threshold | validation cost (INR) |
|---|---|---|
| random forest | 0.30 | 51,900 |
| logistic regression | 0.20 | 56,400 |

Test set, scored once with those thresholds (reference policies: no action = 1,200 x 103 churners = INR 123,600;
offer everybody = 300 x 377 stayers = INR 113,100):

| model | TN | FP | FN | TP | precision | recall | F1 | cost (INR) |
|---|---|---|---|---|---|---|---|---|
| random forest | 311 | 66 | 29 | 74 | 0.529 | 0.718 | 0.609 | 54,600 |
| logistic regression | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 |

**Selected model: random forest**, chosen on validation cost (51,900 against 56,400), not on the test result. The
random forest wins the validation cost by about INR 4,500 and has the higher precision and test accuracy (0.802 against
0.752 from the counts above), so it wastes fewer offers; the price is that it is harder to explain to the retention
desk than the logistic regression, whose coefficients read directly as "more support calls, more risk". The validation
cost curve is nearly flat around the optimum, so the two models are close, and the logistic regression happens to be
cheaper on this test set (INR 51,000); that difference is small against the no-action cost and was not used to choose.
The selected model meets all three test bars: cost INR 54,600 = 44% of the no-action cost (limit 60%, INR 74,160),
recall 0.718 (at least 0.55), F1 0.609 (at least 0.50).

### Task 7 — Explain, persist, score

(a) Five most important features of the random forest (`feature_importances_`, names from `get_feature_names_out()`):

| feature | importance | business reading |
|---|---|---|
| `support_calls_90d` | 0.198 | frequent calls to the support desk signal an unhappy subscriber |
| `recency_days` | 0.090 | the longer since the last successful recharge, the closer to lapsing |
| `tenure_months` | 0.082 | newer subscribers leave more than established ones |
| `n_success_6m` | 0.079 | fewer successful recharges means weaker payment habit |
| `hd_hours_per_week` | 0.067 | viewing behaviour carries some signal about engagement |

Logistic-regression coefficients (standardised features; positive raises churn risk):

| feature | coefficient | business reading |
|---|---|---|
| `support_calls_90d` | +1.075 | each extra standard deviation of support calls sharply raises the odds of leaving |
| `tenure_months` | −0.511 | long-standing subscribers are loyal |
| `n_failed_6m` | +0.211 | failed recharges are friction that often ends in a lapse |
| `recency_days` | +0.273 | a long gap since the last successful recharge raises risk |

(b) The selected pipeline is saved with `joblib.dump` to `outputs/churn_model.joblib` (fitted on the training rows
only, so the validation-chosen threshold of 0.30 stays valid). Reloading it with `joblib.load` reproduces the original
test probabilities exactly (`numpy.array_equal` is true on all 480 rows, and so are the thresholded predictions).

(c) `outputs/test_scores.csv` has one row per test subscriber (480 rows): `subscriber_id`, `churn_probability`,
`churned` (the true label).

(d) No imputer, scaler, encoder or threshold search saw test rows. Order of use: (1) imputer, scaler, encoder and
models were fit on the training rows only (the grid searches cross-validate inside those rows); (2) the validation rows
were used for the baseline comparison, the cost-optimal thresholds and the model choice; (3) the test rows were scored
once, after the thresholds and the model were fixed.

Acceptance: class balance, feature counts, split sizes, preprocessing statistics, baselines, CV scores, thresholds,
test counts and importances match the brief's references; the two leakage columns are excluded from every model.

## Part C — Segments, Spend Model and Revenue at Risk

Scripts: `part_c/cluster.py`, `segments.py`, `spend_model.py`, `revenue_at_risk.py`. Reads `data/clean/subscribers.csv`
(Part A) and `outputs/test_scores.csv` (Part B). Seed 42 everywhere.

### Task 1 — K-means

Features `tenure_months`, `hours_watched_per_week`, `monthly_recharge_inr` for all 2,400 subscribers, standardised with
`StandardScaler`; `KMeans(n_clusters=K, n_init=10, random_state=42)`.

| K | inertia | silhouette | inertia drop from K−1 |
|---|---|---|---|
| 2 | 3,728.2 | 0.420 | – |
| 3 | 2,813.0 | 0.346 | 915 |
| 4 | 2,193.9 | 0.340 | 619 |
| 5 | 1,781.1 | 0.343 | 413 |
| 6 | 1,502.5 | 0.344 | 279 |
| 7 | 1,292.8 | 0.364 | 210 |
| 8 | 1,191.4 | 0.336 | 101 |

Reading the elbow: the inertia drop shrinks steadily (915, 619, 413, 279, ...) with no sharp kink; the curve bends
gently around K = 4 to 5. The silhouette scores for K = 3, 4, 5 are level (0.346, 0.340, 0.343), so they do not
separate the three candidates either. **Chosen K = 4**, on business interpretability: K = 3 merges light viewers with
mainstream viewers, who need different treatment; K = 5 splits the new-subscriber group into two groups with the same
treatment (35% and 28% churn). K = 4 gives four segments a retention desk can act on.

K = 8 always has lower inertia than K = 2 because inertia is the total squared distance to the nearest centre, and
extra centres can only bring points closer (at K = number of subscribers it would be 0). K = 2 has the best silhouette
because the data splits cleanly into two broad groups, while finer splits cut through dense regions and leave points
near cluster borders; inertia always rewards a larger K and silhouette rewards the coarsest one, so neither fact alone
picks K.

### Task 2 — Segment profile, names, assignment

K = 4, label used only to describe the segments (never to build them):

| segment_id | name | size | mean tenure (months) | mean hours / week | mean monthly recharge (INR) | churn rate | recommended action |
|---|---|---|---|---|---|---|---|
| 0 | Light Value | 593 | 23.6 | 7.1 | 301 | 22% | Engage: low-cost content packs and plan-fit advice to lift viewing before they lapse |
| 1 | Steady Mainstream | 543 | 34.2 | 22.2 | 560 | 13% | Grow: offer HD upgrade or add-on packs and nudge to auto-renew |
| 2 | **Premium** (highest mean recharge) | 480 | 34.2 | 33.6 | 942 | 11% | Protect: priority support and early-renewal perks; no discount needed |
| 3 | **At-Risk** (highest churn) | 784 | 6.3 | 14.9 | 514 | 33% | Act first: proactive retention call, auto-renew setup and a retention offer |

Cluster numbers are only labels with no order; the names are assigned from the profile (highest mean recharge, highest
churn rate, then heavier or lighter viewing for the other two). `outputs/segments.csv` has `subscriber_id`,
`segment_id`, `segment_name` for all 2,400 subscribers.

New subscriber (tenure 4 months, 15 hours per week, monthly recharge INR 520), assigned by hand: scale with the fitted
scaler's mean and standard deviation, compute the Euclidean distance to each centroid, take the nearest.

| segment | distance |
|---|---|
| At-Risk | 0.15 |
| Light Value | 1.71 |
| Steady Mainstream | 2.09 |
| Premium | 3.12 |

The nearest centroid is At-Risk (0.15; next nearest Light Value at 1.71) and `kmeans.predict` returns the same
segment.

### Task 3 — Collinearity and the spend model

(a) Correlation of the four viewing features, pairs with |r| above 0.9:

| pair | r |
|---|---|
| hours_watched_per_week – hd_hours_per_week | 0.979 |
| hours_watched_per_week – sports_hours_per_week | 0.947 |
| hours_watched_per_week – channels_watched | 0.938 |
| hd_hours_per_week – sports_hours_per_week | 0.927 |
| hd_hours_per_week – channels_watched | 0.921 |

(`sports_hours_per_week` – `channels_watched` is 0.891, below the line.)

(b) Retained subscribers only (`churned = 0`), target `next_cycle_recharge_inr`, seven features
(`monthly_recharge_inr`, `tenure_months`, the four viewing features, `support_calls_90d`),
`train_test_split(test_size=0.2, random_state=42)`: 1,508 train rows, 378 test rows. Each model is a `StandardScaler`
then the estimator; alpha chosen by `GridSearchCV(cv=5, scoring="r2")` over {0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30,
100} on the training rows.

| model | best alpha | CV R² | test R² | test MAE (INR) | test RMSE (INR) |
|---|---|---|---|---|---|
| LinearRegression | – | 0.994 | 0.993 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.994 | 0.993 | 20.16 | 24.70 |
| Lasso (`max_iter=10000`) | 0.1 | 0.994 | 0.993 | 20.11 | 24.65 |

All three predict equally well, so regularisation buys no accuracy here; its value is in the coefficients (below).

(c) Lasso sets exactly zero: `tenure_months`, `hours_watched_per_week`, `channels_watched`. These three carry no
information beyond what the others already hold: total hours and channels watched are almost fully explained by the
HD and sports hours (r above 0.9), so once those two and the plan price are in the model they add nothing. The L1
penalty keeps one feature from a correlated group and shrinks the redundant ones to exactly zero, because zeroing a
redundant feature costs almost no fit.

(d) Stability: five random 80% subsamples of the training rows (`X_train.sample(frac=0.8, random_state=k)`, k = 0..4),
refit `StandardScaler` + `LinearRegression` and `StandardScaler` + `Ridge(alpha=30)`, coefficient of
`hours_watched_per_week` on standardised data:

| model | the five coefficients | population std (`np.std`, ddof=0) | sample std (ddof=1) |
|---|---|---|---|
| LinearRegression | −5.73, −1.71, −4.84, −7.74, −4.73 | 1.95 | 2.17 |
| Ridge(alpha=30) | 13.26, 15.55, 13.58, 13.02, 13.79 | 0.90 | 1.00 |

The Ridge figure is clearly smaller. With correlated features a single coefficient of ordinary regression is not
trustworthy: it swings with which rows happen to be in the sample, and the model can trade weight between
`hours_watched_per_week`, `hd_hours_per_week` and `sports_hours_per_week` with almost no change in fit. Ridge is more
stable because the penalty spreads weight across the correlated features, but that also shows that the coefficient is
not "the effect of hours" (it even changes sign from −5 to +13 between the two methods), so we trust predictions from
these models, not the meaning of any one correlated coefficient.

### Task 4 — Revenue at risk

For all 480 test subscribers (including those who left), predicted next-cycle recharge from the best Ridge pipeline
(alpha 0.01) and `revenue_at_risk_inr = churn_probability x predicted_next_recharge_inr`, with `churn_probability` from
`outputs/test_scores.csv` (Part B random forest). The 15 highest are in `outputs/retention_priority.csv`:

| subscriber_id | churn_probability | predicted next recharge (INR) | revenue at risk (INR) | segment | churned |
|---|---|---|---|---|---|
| TP00798 | 0.828 | 973.56 | 805.91 | Premium | 1 |
| TP02346 | 0.729 | 1,012.07 | 737.67 | Premium | 1 |
| TP02228 | 0.585 | 1,194.10 | 698.21 | Premium | 1 |
| TP00923 | 0.525 | 1,298.76 | 681.43 | Premium | 1 |
| TP00986 | 0.704 | 908.66 | 639.42 | At-Risk | 1 |
| TP00061 | 0.685 | 866.39 | 593.16 | At-Risk | 1 |
| TP00453 | 0.570 | 1,037.07 | 590.93 | At-Risk | 1 |
| TP01620 | 0.648 | 893.39 | 578.53 | At-Risk | 1 |
| TP00188 | 0.647 | 784.09 | 507.38 | Steady Mainstream | 1 |
| TP01548 | 0.367 | 1,320.75 | 484.83 | Premium | 0 |
| TP02317 | 0.432 | 1,116.05 | 482.49 | Premium | 1 |
| TP01015 | 0.398 | 1,195.13 | 476.12 | Premium | 0 |
| TP00834 | 0.653 | 726.82 | 474.83 | At-Risk | 1 |
| TP02113 | 0.757 | 621.59 | 470.50 | Steady Mainstream | 1 |
| TP00789 | 0.438 | 1,069.05 | 468.49 | Premium | 0 |

Sum of revenue at risk for the 15: INR 8,689.90. **12 of the 15 actually churned** (the base rate in the test set is
21.5%; the bar is at least 9). This list is built from test-set subscribers whose outcome is already known, so it
illustrates the method and is not a forward-looking evaluation. Two further caveats: the spend model was trained on
retained subscribers only, so for a subscriber who left the prediction means "what they would have recharged had they
stayed"; and the Ridge training rows (a separate 80/20 split of the retained subscribers, also seed 42) happen to
contain all 377 retained subscribers of the Part B test set, including the 3 retained subscribers in the list
(TP01548, TP01015, TP00789), so their predicted recharge is in-sample. This does not touch the churn model, and the
effect on the prediction is negligible (cross-validated R² 0.994 against test R² 0.993), but it is a reason not to
read the INR figures as out-of-sample estimates.

Acceptance: the K-means table, chosen-K profile and by-hand assignment, the correlation pairs, the three regression
results, the Lasso zeros and the stability comparison match the references; `outputs/segments.csv` has 2,400 rows and
`outputs/retention_priority.csv` has 15.

## Part D — Support Copilot: Prompts, Validation, Retrieval, Retention Briefs

Scripts: `llm_client.py`, `part_d/demo_client.py`, `part_d/classify_tickets.py`, `part_d/extract_tickets.py`,
`part_d/rag.py` (library), `part_d/eval_rag.py`, `part_d/schemas.py`, `copilot.py`. Reads the database (Part A), the saved
model (Part B), `outputs/segments.csv` and `outputs/retention_priority.csv` (Part C). All model calls go through
`mock_llm.py`; `mock_llm.reset()` is called before each independent run.

### Task 1 — A reliable client for the chat API

`llm_client.call_llm(messages, temperature=0.0, max_tokens=300)` builds the `Authorization: Bearer ...` and
`Content-Type` headers and the payload (`model` `"openai/gpt-4o-mini"`, `messages`, `temperature`, `max_tokens`), calls
`mock_llm.post(mock_llm.URL, headers=..., json=...)`, checks `status_code` and returns the text only on 200. It retries
on **429 only**, at most 3 retries, waiting `BASE_DELAY x 2**n` seconds before retry number n (n = 0, 1, 2;
`BASE_DELAY = 0.05`); on 400, 401 and 404 it raises `LLMError` at once without retrying. When `finish_reason` is
`"length"` it logs a warning that the reply was cut off. Every function has a docstring. Setting `LLM_MODE=live` makes the
same function use `requests.post` against the real URL with the key read from the environment (see Reproduce); the code
contains no key and no live call is made in grading.

Demonstrations (`python -m part_d.demo_client`, `mock_llm.reset()` before each):

| check | result |
|---|---|
| (a) request with no `Authorization` header / request to a wrong URL | 401 / 404 |
| (b) `max_tokens=3` | `finish_reason` = `"length"` |
| (c) "What is my name?" alone | "I do not know your name." |
| (c) same question after "My name is Asha." and an assistant reply in the same `messages` list | "Your name is Asha." |
| (d) 30 simple calls in a loop | exactly 3 rate-limited (429) responses, all recovered by the retry; 33 calls to `post` in total |

The model has no memory: it only knows what is in the `messages` list of the current call, so the conversation history
has to be sent every time.

### Task 2 — Prompt design and few-shot classification

`ChatPromptTemplate.from_messages(...) | call function | StrOutputParser()`; the function turns the prompt's messages
(`.to_messages()`, each with `.type` system / human / ai and `.content`) into API messages and calls `call_llm`. The 146
readable tickets (the four `...` tickets dropped) were run through three system prompts, with `mock_llm.reset()` before
each run:

| prompt | outputs that are one of the four valid labels | correct against `true_category` | accuracy | rate-limited calls recovered |
|---|---|---|---|---|
| weak: `TICKET CLASSIFIER. Classify the ticket.` | 0 of 146 | 0 | 0.00% | 18 |
| strong zero-shot: marker, role, task, the four allowed labels, "respond with only the label ... do not create new labels" | 146 of 146 | 123 | 84.25% | 18 |
| few-shot: the strong prompt plus the 13 examples as `Ticket: <text>` newline `Label: <label>` | 146 of 146 | 142 | 97.26% | 18 |

`outputs/ticket_classification.csv` has `ticket_id`, `true_category`, `zero_shot`, `few_shot`.

The four tickets few-shot still gets wrong: T0041 (true plan_change, predicted billing: "My last recharge went through
fine, now I want to move to the Premium plan."), T0094 (true cancellation, predicted signal: "I want to cancel my
subscription because the picture keeps freezing."), T0110 and T0136 (true signal, predicted cancellation: "I do not want
to cancel, but there is no signal since last night."). What they have in common: each mentions two intents, the real
request plus a second topic named in passing, and the model follows the louder keyword. Fix: add a few labelled examples
of exactly this mixed pattern (label = what the customer asks us to do, not the reason or the thing they deny), and
add an instruction to label by the requested action.

Chain-of-thought prompting is worth its extra tokens when the answer needs several dependent reasoning steps (for example
weighing which of two competing intents is the real request); it is not needed here because the task is a single
look-up over four labels that few-shot already solves at 97%, and reasoning text would multiply the tokens (and cost) on
every one of the 146 tickets.

### Task 3 — Validated structured extraction with retry and graceful failure

Pydantic model `TicketRecord` (`part_d/schemas.py`): `subscriber_id` (optional string), `category` (Literal billing,
signal, plan_change, cancellation, other), `urgency` (int, `Field(ge=1, le=5)`), `wants_refund` (bool). What Pydantic does
with three hand-made inputs:

| input | result |
|---|---|
| `urgency="3"` | converted to the integer 3 |
| `urgency=9` | `ValidationError`: field `urgency`, error type `less_than_equal` |
| `category="refund"` | `ValidationError`: field `category`, error type `literal_error` |

Chain: prompt (system message starting `TICKET EXTRACTOR` that embeds `parser.get_format_instructions()` through the
prompt's `partial`; human message exactly the ticket text) | the same call function | `PydanticOutputParser`. All 150
tickets of `tickets.csv` were processed in file order after `mock_llm.reset()`. When the parser raises
`OutputParserException` the bad reply is appended as an assistant message followed by a user message starting
`VALIDATION ERROR:` and the error text, up to 2 retries; a ticket that still fails is recorded with status
`manual_review` and the run carries on. `outputs/ticket_extractions.jsonl` has one line per ticket: `ticket_id`,
`status`, `attempts`, `record` (the record via `model_dump_json()`, or `null`).

| outcome | tickets |
|---|---|
| valid on the first attempt | 118 |
| valid after one retry | 28 |
| `manual_review` (the four unreadable `...` tickets) | 4 |
| first-attempt failures, total | 32 |
| of which: reply is not valid JSON (12 wrapped in chatty prose, 4 unreadable tickets) | 16 |
| of which: valid JSON that breaks the schema (6 with `urgency` 7, 10 with a category outside the list) | 16 |
| rate-limited responses recovered | 23 |

Among the 146 valid records, 31 have `wants_refund` true and 75 have a null `subscriber_id`. In production a
`manual_review` ticket would go to a human agent's queue with the raw text and the model's last reply attached, so the
customer is never dropped and the failure rate can be monitored.

### Task 4 — Retrieval-augmented policy assistant

(a) **Chunk.** `chunk_text(text, size=400, overlap=60)`: chunks start at 0, 340, 680, ... (every `size - overlap`
characters), each is `text[start:start+size]`, and a start is used only while `start + overlap < len(text)`.

| file | chunks |
|---|---|
| cancellation_policy.txt | 2 |
| plan_change_policy.txt | 3 |
| recharge_and_refund_policy.txt | 3 |
| retention_offers_policy.txt | 3 |
| technical_support_policy.txt | 2 |
| **total** | **13** |

(b) **Embed and store.** `chromadb.Client()` (in memory), a collection with cosine distance
(`configuration={"hnsw": {"space": "cosine"}}`), similarity reported as `1 - distance`, embedding function
**`SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")`** (not the ONNX one), unique chunk ids
(`<file>::<index>`) and metadata `{source, chunk}`. `retrieve(query, k=3)` returns source, similarity and text.

(c) **Evaluate retrieval** on the 16 questions of `policy_eval.csv`:

| measure | result |
|---|---|
| answerable questions with the correct file in the top 3 | 12 of 12 |
| answerable questions with the correct file at top 1 | 12 of 12 |
| top-1 similarity, 12 answerable questions | 0.334 to 0.637 (mean 0.514) |
| top-1 similarity, 4 unanswerable questions | 0.069, −0.047, 0.295, 0.304 |
| keyword baseline top-1 correct (shared lower-case words minus `mock_llm.STOP`, ties to the alphabetically first file) | 9 of 12 |

Meaning-based search beats keyword matching here because the questions are worded differently from the policy
sentences ("top-up money was deducted" against "amount is debited"), so shared words are few and common words pull the
count towards the wrong file, while embeddings place paraphrases close together. The unanswerable question closest to
being mistaken for an answerable one is "Is international roaming available on the mobile app?" (0.304, matched to a
plan-change chunk about regional language packs): it is a plausible-sounding question about a service feature, so its
nearest chunk is only loosely related but not unrelated, and it sits only 0.030 below the lowest answerable question
(0.334, "My picture keeps breaking up and freezing..."); "Does the company offer a student discount?" is next at 0.295,
matched to the retention-offers chunk, where discounts are the topic.

(d) **Calibrate and ground.** The rejection threshold is the midpoint between the lowest answerable top-1 similarity
(0.334) and the highest unanswerable one (0.304): 0.319, **0.32**. Honest margin: the two ranges are only 0.030 apart, so
a different embedding build (another library version or the ONNX variant) could move a borderline question across the
line; with this build no result flipped: all 12 answerable questions stay above 0.32 and all 4 unanswerable stay below
it. `answer(question)` returns exactly `I don't have enough information to answer that.` without calling the model when
the best similarity is below the threshold; otherwise it sends a system message starting `POLICY ASSISTANT` telling the
model to answer using only the context (and to say it lacks information otherwise) and a user message
`CONTEXT:` newline, the three chunks each preceded by `[<file name>]` on its own line and separated by blank lines,
newline `QUESTION:` newline, the question. Stray line breaks from a chunk boundary are ignored when checking that the
expected fact is present. All 16 questions were run with the grounded prompt and with an ungrounded prompt (system
message `POLICY ASSISTANT. Answer the question.`, no threshold); results are in `outputs/rag_eval.csv` (`question`,
`expected_file`, `top1_source`, `top1_similarity`, `hit_at_3`, `grounded_answer`, `ungrounded_answer`).

| prompt | result |
|---|---|
| grounded | 12 of 12 answerable questions contain the expected fact; 4 of 4 unanswerable questions get the fallback sentence |
| ungrounded | every one of the 16 questions gets the same confident invented answer ("As of my last update, this is usually processed within 3 working days and the fee is typically INR 500.") |

(e) **Chunk size matters.** Rebuilt with `size=200, overlap=30` and the same threshold:

| setting | chunks | expected fact in the top-3 chunks | grounded answers containing the fact |
|---|---|---|---|
| 400 / 60 | 13 | 12 of 12 | 12 of 12 |
| 200 / 30 | 25 | 11 of 12 | 8 of 12 |

Smaller chunks lose information because a policy sentence of two clauses no longer fits in one chunk: boundaries cut
the sentence that carries the fact, so the answer is a fragment (three answers broke mid-sentence), and in one case the
fact ("twice", about auto-renew retries) did not reach the top 3 at all and the question fell back to "not enough
information".

### Task 5 — The Retention Copilot

`copilot.build_brief(subscriber_id)`, run for the 15 subscribers of `outputs/retention_priority.csv`:

1. Reads `tenure_months` and the failed-recharge count from `data/tataplay.db` with SQL, and builds the full feature row
   with the same `features.build_features` function Part B trains with (`n_success_6m`, `n_failed_6m`, `recency_days`
   are computed from the recharges as of 2026-03-31; a subscriber without recharge rows gets 0 counts). SQLite NULLs
   (Python `None`) are converted to `NaN` with `replace({None: np.nan})` before the pipeline, otherwise a missing
   `payment_mode` would be treated as a category and the probability would change.
2. Takes `churn_probability` from the file, re-scores the subscriber with the loaded `outputs/churn_model.joblib` and
   asserts the two agree to 4 decimals (they do for all 15); `risk_band` is High at 0.40 or more, Medium at 0.20 or
   more, otherwise Low.
3. Reads the segment name from `outputs/segments.csv`.
4. Retrieves the top 3 policy chunks with the query `retention offer for a {risk_band} risk subscriber with
   {tenure_months} months tenure and {n_failed} failed recharges`.
5. Calls the model with a system message starting `RETENTION BRIEF` (reply with one JSON object only, use only the policy
   context) and a user message `FACTS:` newline, the lines `subscriber_id`, `risk_band`, `tenure_months`,
   `failed_recharges_6m` (integers, cast with `int(...)`), `segment`, a blank line, `POLICY CONTEXT:` newline and the
   three chunks each preceded by `[<file name>]`.
6. Validates the reply with the Pydantic model `RetentionBrief` (`subscriber_id` string, `risk_band` Literal High /
   Medium / Low, `recommended_action` string, `policy_source` string) using the same parse-and-retry approach as task 3,
   plus my own checks: the returned `subscriber_id` and `risk_band` must equal the ones sent, and `policy_source` must
   be the name of a real policy file.

`outputs/retention_briefs.jsonl` has one line per subscriber with the facts and the validated brief.

| result | value |
|---|---|
| briefs valid and consistent | 15 of 15 |
| per risk band | High 13, Medium 2, Low 0 |
| per distinct recommended action | auto-renew setup call and 7 day grace extension 4; loyalty discount of 15 percent on the next three recharges 4; free add-on pack for 2 months 5; "No retention offer applies; keep monitoring the account." 2 |
| `policy_source` | `retention_offers_policy.txt` for all 15 |

Rule check (from `retention_offers_policy.txt`), every brief follows it:

| rule | subscribers it applies to | briefs that follow it |
|---|---|---|
| High with 3 or more failed recharges → auto-renew setup call and 7 day grace extension | 4 | 4 |
| otherwise High with tenure of 12 months or more → loyalty discount of 15 percent | 4 | 4 |
| otherwise High → free add-on pack for 2 months | 5 | 5 |
| Medium or Low → no offer | 2 | 2 |

One of the 15 (TP01015) has a churn probability of 0.398, just under the 0.40 High cut-off, so it is Medium and gets no
offer; on a different library build it could flip to High (then 14 High and 1 Medium) and the offer counts would shift
with it. What is graded is that the counts agree with the probabilities and the rule, which they do.

Acceptance: `call_llm` behaves as specified for 401, 404, 429 and `"length"` and the four demonstrations reproduce the
references; the three classifier prompts, the extraction run and the retrieval evaluation match the exact references;
the extraction run never crashes and records `manual_review`; grounded answers use only retrieved context, the
unanswerable questions get the exact fallback sentence and the chunk-size comparison is reported; all 15 briefs are
validated by Pydantic, pass the consistency checks and follow the stated rule.

## Limitations and Next Steps

1. **Synthetic data.** Every pattern (churn drivers, ticket wording, policy text) was generated by a script, so the
   scores say how well the methods work on clean, well-behaved data, not how a real Tata Play book would behave; real
   churn is noisier and has drift.
2. **A single time window.** The model learns from six monthly cycles ending on 2026-03-31 and predicts one month
   (April 2026). Seasonality, plan-price changes and campaigns are not seen, and there is no out-of-time test.
3. **A deterministic mock instead of a real model.** `mock_llm.py` follows its prompt rules exactly (bare label only if
   told "only the label", answers only from context, fixed paraphrase table). A real model is less obedient and less
   repeatable, so the 97% classifier accuracy, the 12 of 12 grounded answers and the clean extraction counts would be
   lower and noisier in production, and the prompts would need retesting on a real endpoint.
4. **The priority list is built from test-set subscribers whose outcome is already known.** Revenue-at-risk and the
   "12 of 15 churned" figure illustrate the method; they are not a forward-looking evaluation. The spend model's
   training rows also contain every retained Part B test subscriber (both splits use seed 42).
5. **A thin retrieval-threshold margin.** The calibrated threshold 0.32 sits in a window only 0.030 wide between the
   lowest answerable (0.334) and highest unanswerable (0.304) question; with 16 questions this is a fragile estimate,
   and one subscriber (TP01015, probability 0.398) sits right on the High cut-off.
6. **Small validation and test sets.** With 480 subscribers (103 churners) per set, threshold choice and test
   precision/recall carry noticeable sampling error; the validation cost curve is nearly flat around the optimum.
7. **Reproducibility depends on library versions.** Numbers were produced with the versions listed in Overview; other
   versions of scikit-learn or the embedding model can shift scores slightly (the brief states the tolerances). The
   first run needs an internet connection once, to download the embedding model.

Next steps: validate the Copilot on a real hosted model with a held-out labelled ticket set; evaluate the churn model
out of time (train on earlier months, test on a later one) and monitor drift; calibrate the probabilities and re-derive
the risk-band cut-offs from the cost model; grow the retrieval evaluation set so the rejection threshold has a
measurable margin; and route `manual_review` tickets and retention briefs through a human review queue with feedback
logged for retraining.
