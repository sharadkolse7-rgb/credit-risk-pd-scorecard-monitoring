-- DuckDB-compatible monitoring queries.
-- Score bands: approval, booked bad rate and mean PD by month.
SELECT application_month,
       COUNT(*) AS applicants,
       AVG(approved) AS legacy_approval_rate,
       AVG(CASE WHEN approved = 1 THEN default_12m END) AS booked_bad_rate,
       AVG(true_pd) AS mean_synthetic_true_pd
FROM applications
GROUP BY application_month
ORDER BY application_month;

-- Vintage view for booked accounts.
SELECT application_month AS vintage,
       COUNT(*) AS booked,
       AVG(default_12m) AS bad_rate_12m
FROM applications
WHERE approved = 1
GROUP BY application_month
ORDER BY vintage;
