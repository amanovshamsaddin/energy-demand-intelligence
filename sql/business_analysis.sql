
-- =========================================================
-- ENERGY DEMAND INTELLIGENCE
-- Victorian Electricity Market Analysis
-- Source: Australian Energy Market Operator (AEMO)
-- Period: January 2022 - December 2025
-- Database: DuckDB
-- Timezone: Fixed AEST (UTC+10)
-- =========================================================


-- 01. MARKET OVERVIEW
-- What are the fundamental electricity market indicators?

SELECT
    COUNT(*) AS total_hours,
    ROUND(AVG(demand_mw), 2) AS average_demand_mw,
    ROUND(MAX(peak_demand_mw), 2) AS peak_demand_mw,
    ROUND(MIN(min_demand_mw), 2) AS minimum_demand_mw,
    ROUND(AVG(price_aud_mwh), 2) AS average_price,
    ROUND(MAX(max_price_aud_mwh), 2) AS maximum_price,
    ROUND(MIN(min_price_aud_mwh), 2) AS minimum_price
FROM main.demand_hourly;


-- 02. ANNUAL MARKET PERFORMANCE
-- How has electricity demand changed over time?

SELECT
    EXTRACT(YEAR FROM hour_start_aest) AS year,
    COUNT(*) AS total_hours,
    ROUND(AVG(demand_mw), 2) AS average_demand_mw,
    ROUND(MAX(peak_demand_mw), 2) AS peak_demand_mw,
    ROUND(SUM(demand_mw), 2) AS estimated_energy_mwh,
    ROUND(AVG(price_aud_mwh), 2) AS average_price
FROM main.demand_hourly
GROUP BY year
ORDER BY year;


-- 03. HOURLY DEMAND PROFILE
-- Which hours experience the greatest demand?

SELECT
    EXTRACT(HOUR FROM hour_start_aest) AS hour_of_day,
    ROUND(AVG(demand_mw), 2) AS average_demand_mw,
    ROUND(MAX(peak_demand_mw), 2) AS maximum_demand_mw,
    ROUND(AVG(price_aud_mwh), 2) AS average_price
FROM main.demand_hourly
GROUP BY hour_of_day
ORDER BY hour_of_day;


-- 04. SEASONAL DEMAND ANALYSIS
-- Which Australian seasons experience the highest demand?

WITH seasonal_data AS (
    SELECT
        *,
        CASE
            WHEN EXTRACT(MONTH FROM hour_start_aest)
                IN (12, 1, 2) THEN 'Summer'
            WHEN EXTRACT(MONTH FROM hour_start_aest)
                IN (3, 4, 5) THEN 'Autumn'
            WHEN EXTRACT(MONTH FROM hour_start_aest)
                IN (6, 7, 8) THEN 'Winter'
            ELSE 'Spring'
        END AS season
    FROM main.demand_hourly
)

SELECT
    season,
    ROUND(AVG(demand_mw), 2) AS average_demand_mw,
    ROUND(MAX(peak_demand_mw), 2) AS peak_demand_mw,
    ROUND(STDDEV_SAMP(demand_mw), 2) AS demand_volatility,
    ROUND(AVG(price_aud_mwh), 2) AS average_price
FROM seasonal_data
GROUP BY season
ORDER BY average_demand_mw DESC;


-- 05. WEEKDAY VS WEEKEND
-- How does demand change with the working week?
-- Calendar classification uses Melbourne local time.

WITH local_data AS (
    SELECT
        *,
        timezone(
            'Australia/Melbourne',
            timezone('Australia/Brisbane', hour_start_aest)
        ) AS melbourne_time
    FROM main.demand_hourly
),
day_types AS (
    SELECT
        *,
        CASE
            WHEN EXTRACT(ISODOW FROM melbourne_time)
                IN (6, 7) THEN 'Weekend'
            ELSE 'Weekday'
        END AS day_type
    FROM local_data
)

SELECT
    day_type,
    COUNT(*) AS total_hours,
    ROUND(AVG(demand_mw), 2) AS average_demand_mw,
    ROUND(MAX(peak_demand_mw), 2) AS peak_demand_mw,
    ROUND(AVG(price_aud_mwh), 2) AS average_price
FROM day_types
GROUP BY day_type
ORDER BY average_demand_mw DESC;


-- 06. NEGATIVE PRICE ANALYSIS
-- When do negative wholesale prices occur most often?

SELECT
    EXTRACT(HOUR FROM hour_start_aest) AS hour_of_day,
    SUM(negative_price_intervals) AS negative_intervals,
    SUM(observations) AS total_intervals,
    ROUND(
        100.0 * SUM(negative_price_intervals)
        / SUM(observations), 2
    ) AS negative_price_percentage
FROM main.demand_hourly
GROUP BY hour_of_day
ORDER BY negative_price_percentage DESC;


-- 07. EXTREME DEMAND EVENTS
-- What were the 20 highest-demand hourly periods?

SELECT
    hour_start_aest,
    ROUND(demand_mw, 2) AS average_demand_mw,
    ROUND(peak_demand_mw, 2) AS peak_demand_mw,
    ROUND(price_aud_mwh, 2) AS average_price,
    ROUND(max_price_aud_mwh, 2) AS maximum_price,
    RANK() OVER (
        ORDER BY peak_demand_mw DESC
    ) AS demand_rank
FROM main.demand_hourly
ORDER BY demand_rank, hour_start_aest
LIMIT 20;


-- 08. DEMAND AND PRICE RELATIONSHIP
-- How strongly are demand and wholesale prices correlated?

SELECT
    ROUND(
        CORR(demand_mw, price_aud_mwh), 4
    ) AS overall_correlation
FROM main.demand_hourly;
