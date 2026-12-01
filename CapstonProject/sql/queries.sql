-- Part A task 5. Successful recharges only unless stated otherwise.
-- Each query starts at a "-- name:" line; part_a/store_and_query.py runs them from Python.

-- name: q1_revenue_by_plan
SELECT p.plan_name,
       SUM(r.amount_inr)                AS total_revenue_inr,
       ROUND(AVG(r.amount_inr), 2)      AS avg_recharge_inr,
       COUNT(DISTINCT r.subscriber_id)  AS subscribers
FROM recharges r
INNER JOIN subscribers s ON s.subscriber_id = r.subscriber_id
INNER JOIN plans p       ON p.plan_id = s.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_id, p.plan_name
ORDER BY total_revenue_inr DESC;

-- name: q2_never_recharged
-- The status filter sits in the ON clause: in WHERE it would discard the NULL rows we are looking for.
SELECT s.subscriber_id, s.tenure_months
FROM subscribers s
LEFT JOIN recharges r
       ON r.subscriber_id = s.subscriber_id AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;

-- name: q3_rank_within_city
WITH spend AS (
    SELECT s.subscriber_id, s.city, SUM(r.amount_inr) AS total_inr
    FROM subscribers s
    INNER JOIN recharges r ON r.subscriber_id = s.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT subscriber_id, city, total_inr,
       RANK()       OVER (PARTITION BY city ORDER BY total_inr DESC) AS rnk,
       DENSE_RANK() OVER (PARTITION BY city ORDER BY total_inr DESC) AS dense_rnk,
       ROW_NUMBER() OVER (PARTITION BY city ORDER BY total_inr DESC, subscriber_id) AS row_num
FROM spend
ORDER BY city, total_inr DESC, subscriber_id;

-- name: q4_running_total_tp00010
SELECT recharge_id, recharge_date, amount_inr,
       SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id
                             ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_total_inr
FROM recharges
WHERE subscriber_id = 'TP00010' AND status = 'success'
ORDER BY recharge_date, recharge_id;
