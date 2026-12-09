-- name: 1. Overall churn rate and revenue
SELECT COUNT(*)                                   AS customers,
       SUM(churned)                               AS churned_customers,
       ROUND(100.0 * AVG(churned), 1)             AS churn_rate_pct,
       ROUND(SUM(monthly_charges), 0)             AS total_monthly_revenue,
       ROUND(SUM(CASE WHEN churned = 1 THEN monthly_charges END), 0) AS monthly_revenue_lost
FROM customer_360;

-- name: 2. Churn by contract type (GROUP BY)
SELECT contract,
       COUNT(*)                          AS customers,
       ROUND(100.0 * AVG(churned), 1)    AS churn_rate_pct,
       ROUND(AVG(monthly_charges), 2)    AS avg_monthly_charge
FROM customer_360
GROUP BY contract
ORDER BY churn_rate_pct DESC;

-- name: 3. Churn by tenure bucket (CASE WHEN)
SELECT CASE WHEN tenure_months <= 12 THEN '0-12 months'
            WHEN tenure_months <= 24 THEN '13-24 months'
            WHEN tenure_months <= 48 THEN '25-48 months'
            ELSE '49+ months' END        AS tenure_bucket,
       COUNT(*)                          AS customers,
       ROUND(100.0 * AVG(churned), 1)    AS churn_rate_pct
FROM customer_360
GROUP BY tenure_bucket
ORDER BY MIN(tenure_months);

-- name: 4. Does tech support reduce churn? (internet customers only)
SELECT internet_service, tech_support,
       COUNT(*)                          AS customers,
       ROUND(100.0 * AVG(churned), 1)    AS churn_rate_pct
FROM customer_360
WHERE internet_service <> 'No'
GROUP BY internet_service, tech_support
ORDER BY internet_service, churn_rate_pct DESC;

-- name: 5. Riskiest segments vs the company average (CTE + window function)
WITH segment AS (
    SELECT contract, payment_method,
           COUNT(*)       AS customers,
           AVG(churned)   AS churn_rate
    FROM customer_360
    GROUP BY contract, payment_method
    HAVING COUNT(*) >= 100
)
SELECT contract, payment_method, customers,
       ROUND(100 * churn_rate, 1)                                   AS churn_rate_pct,
       ROUND(100 * (churn_rate - (SELECT AVG(churned) FROM customer_360)), 1) AS pts_vs_average,
       RANK() OVER (ORDER BY churn_rate DESC)                       AS risk_rank
FROM segment
ORDER BY risk_rank
LIMIT 5;

-- name: 6. Revenue lost per contract with cumulative share (window function)
SELECT contract,
       ROUND(SUM(monthly_charges), 0) AS monthly_revenue_lost,
       ROUND(100.0 * SUM(SUM(monthly_charges)) OVER (ORDER BY SUM(monthly_charges) DESC)
             / SUM(SUM(monthly_charges)) OVER (), 1) AS cumulative_pct_of_loss
FROM customer_360
WHERE churned = 1
GROUP BY contract
ORDER BY monthly_revenue_lost DESC;
