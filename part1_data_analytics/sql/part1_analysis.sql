-- Part 1 Capstone Analysis
-- Smart City Traffic Intelligence
--
-- Assumptions established in the inspection notebook:
-- 1. traffic_weather_standardised contains exact duplicates removed and standardised weather text.
-- 2. hourly_traffic_enriched contains one traffic-volume observation per timestamp,
--    derived time fields, and holiday labels propagated to the full holiday date.
-- 3. timestamp_weather_features contains one row per timestamp with binary weather indicators.
-- 4. hourly_traffic_with_weather joins the timestamp-level traffic and weather indicators.
-- 5. Numerical weather values are reduced to one row per timestamp with AVG().
--    Invalid 0 K temperatures are treated as NULL using NULLIF(temp, 0).

-- ============================================================
-- VALIDATION
-- ============================================================

SELECT
    'traffic_weather_standardised' AS dataset,
    COUNT(*) AS row_count,
    COUNT(DISTINCT date_time) AS unique_timestamps
FROM traffic_weather_standardised
UNION ALL
SELECT
    'hourly_traffic_enriched',
    COUNT(*),
    COUNT(DISTINCT date_time)
FROM hourly_traffic_enriched
UNION ALL
SELECT
    'hourly_traffic_with_weather',
    COUNT(*),
    COUNT(DISTINCT date_time)
FROM hourly_traffic_with_weather;

-- ============================================================
-- TASK 1.2: ANNUAL TRAFFIC TRENDS, 2012-2017
-- Uses one traffic-volume observation per timestamp.
-- Includes coverage information because 2012 is a partial year.
-- ============================================================

WITH yearly AS (
    SELECT
        year,
        COUNT(*) AS observed_hours,
        COUNT(DISTINCT traffic_date) AS observed_dates,
        SUM(traffic_volume) AS total_traffic_volume,
        ROUND(AVG(traffic_volume), 2) AS average_hourly_traffic
    FROM hourly_traffic_enriched
    WHERE year BETWEEN 2012 AND 2017
    GROUP BY year
),
yearly_change AS (
    SELECT
        year,
        observed_hours,
        observed_dates,
        total_traffic_volume,
        average_hourly_traffic,
        LAG(total_traffic_volume) OVER (ORDER BY year) AS previous_year_total
    FROM yearly
)
SELECT
    year,
    observed_hours,
    observed_dates,
    total_traffic_volume,
    average_hourly_traffic,
    total_traffic_volume - previous_year_total AS change_from_previous_year,
    ROUND(
        100.0 * (total_traffic_volume - previous_year_total)
        / NULLIF(previous_year_total, 0),
        2
    ) AS percentage_change_from_previous_year
FROM yearly_change
ORDER BY year;

-- ============================================================
-- TASK 1.3: TEMPERATURE AROUND NEW YEAR'S DAY AND LABOR DAY
-- FOR 2015, 2016, AND 2017
-- Holiday labels are associated with the complete holiday date.
-- Temperature is reduced to one value per timestamp.
-- ============================================================

WITH numerical_weather_by_timestamp AS (
    SELECT
        date_time,
        AVG(NULLIF(temp, 0)) AS temperature_kelvin
    FROM traffic_weather_standardised
    GROUP BY date_time
),
holiday_temperature AS (
    SELECT
        h.year,
        h.holiday_name,
        h.traffic_date,
        h.date_time,
        h.traffic_volume,
        n.temperature_kelvin
    FROM hourly_traffic_enriched AS h
    INNER JOIN numerical_weather_by_timestamp AS n
        ON h.date_time = n.date_time
    WHERE h.year IN (2015, 2016, 2017)
      AND h.holiday_name IN ('New Years Day', 'Labor Day')
)
SELECT
    year,
    holiday_name,
    traffic_date,
    COUNT(*) AS observed_hours,
    ROUND(AVG(temperature_kelvin), 2) AS average_temperature_kelvin,
    ROUND(AVG(temperature_kelvin) - 273.15, 2) AS average_temperature_celsius,
    ROUND(MIN(temperature_kelvin), 2) AS minimum_temperature_kelvin,
    ROUND(MAX(temperature_kelvin), 2) AS maximum_temperature_kelvin,
    ROUND(AVG(traffic_volume), 2) AS average_traffic_volume
FROM holiday_temperature
GROUP BY year, holiday_name, traffic_date
ORDER BY holiday_name, year;

-- ============================================================
-- TASK 2.1: DESCRIPTIVE STATISTICS FOR TRAFFIC VOLUME
-- SQLite has AVG but no built-in MEDIAN, VARIANCE, or STDDEV.
-- Median is calculated with window functions. Variance and standard
-- deviation use population formulas.
-- ============================================================

WITH ordered AS (
    SELECT
        traffic_volume,
        ROW_NUMBER() OVER (ORDER BY traffic_volume) AS row_number,
        COUNT(*) OVER () AS total_rows
    FROM hourly_traffic_enriched
),
median_value AS (
    SELECT AVG(traffic_volume * 1.0) AS median_traffic_volume
    FROM ordered
    WHERE row_number IN (
        CAST((total_rows + 1) / 2 AS INTEGER),
        CAST((total_rows + 2) / 2 AS INTEGER)
    )
),
summary AS (
    SELECT
        COUNT(*) AS observation_count,
        AVG(traffic_volume) AS mean_traffic_volume,
        AVG(traffic_volume * traffic_volume)
            - AVG(traffic_volume) * AVG(traffic_volume)
            AS population_variance,
        MIN(traffic_volume) AS minimum_traffic_volume,
        MAX(traffic_volume) AS maximum_traffic_volume
    FROM hourly_traffic_enriched
)
SELECT
    observation_count,
    ROUND(mean_traffic_volume, 2) AS mean_traffic_volume,
    ROUND(median_traffic_volume, 2) AS median_traffic_volume,
    ROUND(SQRT(population_variance), 2) AS population_standard_deviation,
    ROUND(population_variance, 2) AS population_variance,
    minimum_traffic_volume,
    maximum_traffic_volume,
    maximum_traffic_volume - minimum_traffic_volume AS traffic_volume_range
FROM summary
CROSS JOIN median_value;

-- ============================================================
-- TASK 2.2: PEARSON CORRELATION, TEMPERATURE VS TRAFFIC
-- Invalid 0 K values are excluded.
-- ============================================================

WITH numerical_weather_by_timestamp AS (
    SELECT
        date_time,
        AVG(NULLIF(temp, 0)) AS temperature_kelvin
    FROM traffic_weather_standardised
    GROUP BY date_time
),
paired AS (
    SELECT
        h.traffic_volume * 1.0 AS traffic_volume,
        n.temperature_kelvin * 1.0 AS temperature_kelvin
    FROM hourly_traffic_enriched AS h
    INNER JOIN numerical_weather_by_timestamp AS n
        ON h.date_time = n.date_time
    WHERE n.temperature_kelvin IS NOT NULL
),
components AS (
    SELECT
        COUNT(*) AS n,
        SUM(temperature_kelvin) AS sum_x,
        SUM(traffic_volume) AS sum_y,
        SUM(temperature_kelvin * traffic_volume) AS sum_xy,
        SUM(temperature_kelvin * temperature_kelvin) AS sum_x2,
        SUM(traffic_volume * traffic_volume) AS sum_y2
    FROM paired
)
SELECT
    n AS observation_count,
    ROUND(
        (n * sum_xy - sum_x * sum_y)
        / NULLIF(
            SQRT(
                (n * sum_x2 - sum_x * sum_x)
                * (n * sum_y2 - sum_y * sum_y)
            ),
            0
        ),
        4
    ) AS pearson_correlation_temperature_traffic
FROM components;

-- ============================================================
-- TASK 3.1 AND 3.2: PROBABILITY AND CONGESTION ANALYSIS
-- Congestion: traffic_volume > 5500
-- Clear weather: has_clear = 1
-- High temperature: temperature_kelvin > 292
-- ============================================================

WITH numerical_weather_by_timestamp AS (
    SELECT
        date_time,
        AVG(NULLIF(temp, 0)) AS temperature_kelvin
    FROM traffic_weather_standardised
    GROUP BY date_time
),
analysis AS (
    SELECT
        h.date_time,
        h.traffic_volume,
        h.has_clear,
        h.has_clouds,
        n.temperature_kelvin,
        CASE WHEN h.traffic_volume > 5500 THEN 1 ELSE 0 END AS is_congested,
        CASE WHEN n.temperature_kelvin > 292 THEN 1 ELSE 0 END AS is_high_temperature
    FROM hourly_traffic_with_weather AS h
    INNER JOIN numerical_weather_by_timestamp AS n
        ON h.date_time = n.date_time
),
counts AS (
    SELECT
        COUNT(*) AS n_total,
        SUM(is_congested) AS n_congested,
        SUM(has_clear) AS n_clear,
        SUM(CASE WHEN is_congested = 1 AND has_clear = 1 THEN 1 ELSE 0 END)
            AS n_congested_and_clear,
        SUM(CASE WHEN is_congested = 1 AND is_high_temperature = 1 THEN 1 ELSE 0 END)
            AS n_congested_and_high_temp
    FROM analysis
)
SELECT
    n_total,
    n_congested,
    n_clear,
    n_congested_and_clear,
    ROUND(1.0 * n_congested / n_total, 6) AS p_congestion,
    ROUND(1.0 * n_clear / n_total, 6) AS p_clear_weather,
    ROUND(1.0 * n_congested_and_clear / n_total, 6) AS p_congestion_and_clear,
    ROUND(1.0 * n_congested_and_clear / NULLIF(n_congested, 0), 6)
        AS p_clear_given_congestion,
    ROUND(1.0 * n_congested_and_high_temp / NULLIF(n_congested, 0), 6)
        AS p_high_temperature_given_congestion,
    ROUND(
        (1.0 * n_congested / n_total) * (1.0 * n_clear / n_total),
        6
    ) AS p_congestion_times_p_clear
FROM counts;

-- Independence comparison: compare p_congestion_and_clear with
-- p_congestion_times_p_clear in the preceding result.

-- ============================================================
-- TASK 3.2: ODDS RATIO OF CONGESTION IN CLEAR VS CLOUDY WEATHER
-- Timestamps with both Clear and Clouds are excluded so the two groups
-- are mutually exclusive for this comparison.
-- ============================================================

WITH analysis AS (
    SELECT
        traffic_volume,
        has_clear,
        has_clouds,
        CASE WHEN traffic_volume > 5500 THEN 1 ELSE 0 END AS is_congested
    FROM hourly_traffic_with_weather
    WHERE (has_clear = 1 AND has_clouds = 0)
       OR (has_clear = 0 AND has_clouds = 1)
),
contingency AS (
    SELECT
        SUM(CASE WHEN has_clear = 1 AND is_congested = 1 THEN 1 ELSE 0 END)
            AS clear_congested,
        SUM(CASE WHEN has_clear = 1 AND is_congested = 0 THEN 1 ELSE 0 END)
            AS clear_not_congested,
        SUM(CASE WHEN has_clouds = 1 AND is_congested = 1 THEN 1 ELSE 0 END)
            AS cloudy_congested,
        SUM(CASE WHEN has_clouds = 1 AND is_congested = 0 THEN 1 ELSE 0 END)
            AS cloudy_not_congested
    FROM analysis
)
SELECT
    clear_congested,
    clear_not_congested,
    cloudy_congested,
    cloudy_not_congested,
    ROUND(
        (1.0 * clear_congested * cloudy_not_congested)
        / NULLIF(clear_not_congested * cloudy_congested, 0),
        4
    ) AS odds_ratio_clear_vs_cloudy
FROM contingency;

-- ============================================================
-- POWER BI VALIDATION QUERIES
-- ============================================================

-- Daily average traffic for 2015, 2016, and 2017
SELECT
    traffic_date,
    year,
    ROUND(AVG(traffic_volume), 2) AS daily_average_traffic,
    COUNT(*) AS observed_hours
FROM hourly_traffic_enriched
WHERE year IN (2015, 2016, 2017)
GROUP BY traffic_date, year
ORDER BY traffic_date;

-- Average traffic by hour for 2017
SELECT
    hour,
    COUNT(*) AS observed_hours,
    ROUND(AVG(traffic_volume), 2) AS average_traffic_volume
FROM hourly_traffic_enriched
WHERE year = 2017
GROUP BY hour
ORDER BY hour;

-- Average traffic by standardised weather condition.
-- Because conditions overlap, this is a presence-based comparison.
SELECT
    weather_condition,
    observation_count_present,
    mean_traffic_volume_present,
    mean_traffic_volume_absent,
    mean_difference_present_minus_absent
FROM (
    SELECT
        'Clear' AS weather_condition,
        SUM(has_clear) AS observation_count_present,
        ROUND(AVG(CASE WHEN has_clear = 1 THEN traffic_volume END), 2)
            AS mean_traffic_volume_present,
        ROUND(AVG(CASE WHEN has_clear = 0 THEN traffic_volume END), 2)
            AS mean_traffic_volume_absent,
        ROUND(
            AVG(CASE WHEN has_clear = 1 THEN traffic_volume END)
            - AVG(CASE WHEN has_clear = 0 THEN traffic_volume END),
            2
        ) AS mean_difference_present_minus_absent
    FROM hourly_traffic_with_weather

    UNION ALL SELECT 'Clouds', SUM(has_clouds),
        ROUND(AVG(CASE WHEN has_clouds = 1 THEN traffic_volume END), 2),
        ROUND(AVG(CASE WHEN has_clouds = 0 THEN traffic_volume END), 2),
        ROUND(AVG(CASE WHEN has_clouds = 1 THEN traffic_volume END)
            - AVG(CASE WHEN has_clouds = 0 THEN traffic_volume END), 2)
    FROM hourly_traffic_with_weather

    UNION ALL SELECT 'Drizzle', SUM(has_drizzle),
        ROUND(AVG(CASE WHEN has_drizzle = 1 THEN traffic_volume END), 2),
        ROUND(AVG(CASE WHEN has_drizzle = 0 THEN traffic_volume END), 2),
        ROUND(AVG(CASE WHEN has_drizzle = 1 THEN traffic_volume END)
            - AVG(CASE WHEN has_drizzle = 0 THEN traffic_volume END), 2)
    FROM hourly_traffic_with_weather

    UNION ALL SELECT 'Fog', SUM(has_fog),
        ROUND(AVG(CASE WHEN has_fog = 1 THEN traffic_volume END), 2),
        ROUND(AVG(CASE WHEN has_fog = 0 THEN traffic_volume END), 2),
        ROUND(AVG(CASE WHEN has_fog = 1 THEN traffic_volume END)
            - AVG(CASE WHEN has_fog = 0 THEN traffic_volume END), 2)
    FROM hourly_traffic_with_weather

    UNION ALL SELECT 'Haze', SUM(has_haze),
        ROUND(AVG(CASE WHEN has_haze = 1 THEN traffic_volume END), 2),
        ROUND(AVG(CASE WHEN has_haze = 0 THEN traffic_volume END), 2),
        ROUND(AVG(CASE WHEN has_haze = 1 THEN traffic_volume END)
            - AVG(CASE WHEN has_haze = 0 THEN traffic_volume END), 2)
    FROM hourly_traffic_with_weather

    UNION ALL SELECT 'Mist', SUM(has_mist),
        ROUND(AVG(CASE WHEN has_mist = 1 THEN traffic_volume END), 2),
        ROUND(AVG(CASE WHEN has_mist = 0 THEN traffic_volume END), 2),
        ROUND(AVG(CASE WHEN has_mist = 1 THEN traffic_volume END)
            - AVG(CASE WHEN has_mist = 0 THEN traffic_volume END), 2)
    FROM hourly_traffic_with_weather

    UNION ALL SELECT 'Rain', SUM(has_rain),
        ROUND(AVG(CASE WHEN has_rain = 1 THEN traffic_volume END), 2),
        ROUND(AVG(CASE WHEN has_rain = 0 THEN traffic_volume END), 2),
        ROUND(AVG(CASE WHEN has_rain = 1 THEN traffic_volume END)
            - AVG(CASE WHEN has_rain = 0 THEN traffic_volume END), 2)
    FROM hourly_traffic_with_weather

    UNION ALL SELECT 'Smoke', SUM(has_smoke),
        ROUND(AVG(CASE WHEN has_smoke = 1 THEN traffic_volume END), 2),
        ROUND(AVG(CASE WHEN has_smoke = 0 THEN traffic_volume END), 2),
        ROUND(AVG(CASE WHEN has_smoke = 1 THEN traffic_volume END)
            - AVG(CASE WHEN has_smoke = 0 THEN traffic_volume END), 2)
    FROM hourly_traffic_with_weather

    UNION ALL SELECT 'Snow', SUM(has_snow),
        ROUND(AVG(CASE WHEN has_snow = 1 THEN traffic_volume END), 2),
        ROUND(AVG(CASE WHEN has_snow = 0 THEN traffic_volume END), 2),
        ROUND(AVG(CASE WHEN has_snow = 1 THEN traffic_volume END)
            - AVG(CASE WHEN has_snow = 0 THEN traffic_volume END), 2)
    FROM hourly_traffic_with_weather

    UNION ALL SELECT 'Squall', SUM(has_squall),
        ROUND(AVG(CASE WHEN has_squall = 1 THEN traffic_volume END), 2),
        ROUND(AVG(CASE WHEN has_squall = 0 THEN traffic_volume END), 2),
        ROUND(AVG(CASE WHEN has_squall = 1 THEN traffic_volume END)
            - AVG(CASE WHEN has_squall = 0 THEN traffic_volume END), 2)
    FROM hourly_traffic_with_weather

    UNION ALL SELECT 'Thunderstorm', SUM(has_thunderstorm),
        ROUND(AVG(CASE WHEN has_thunderstorm = 1 THEN traffic_volume END), 2),
        ROUND(AVG(CASE WHEN has_thunderstorm = 0 THEN traffic_volume END), 2),
        ROUND(AVG(CASE WHEN has_thunderstorm = 1 THEN traffic_volume END)
            - AVG(CASE WHEN has_thunderstorm = 0 THEN traffic_volume END), 2)
    FROM hourly_traffic_with_weather
)
ORDER BY mean_traffic_volume_present DESC;
