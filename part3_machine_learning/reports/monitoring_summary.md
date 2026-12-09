# Model Monitoring Summary

## Overall status: ALERT / Requires investigation

The monitoring simulation compares a chronological reference window with a later current window using Population Stability Index (PSI).

## Policy

- PSI < 0.10: STABLE
- 0.10 <= PSI < 0.25: MODERATE
- PSI >= 0.25: SIGNIFICANT
- Overall ALERT is triggered when at least one monitored feature is SIGNIFICANT.

## Window details

- Reference rows: 24,345
- Reference period: 2012-10-02T09:00:00 to 2016-11-20T05:00:00
- Current rows: 16,230
- Current period: 2016-11-20T06:00:00 to 2018-09-30T23:00:00
- Requested reference quantile bins: 10

## Drift counts

- STABLE: 7
- MODERATE: 0
- SIGNIFICANT: 1

## Feature results

| Feature | PSI | Level | Status | Reference mean | Current mean |
|---|---:|---|---|---:|---:|
| clouds_all | 0.305068 | SIGNIFICANT | ALERT / Requires investigation | 44.8738 | 43.1923 |
| temp_celsius | 0.015742 | STABLE | PASS / Normal | 8.2815 | 8.1567 |
| rain_1h | 0.014704 | STABLE | PASS / Normal | 0.1096 | 0.0264 |
| snow_1h | 0.004902 | STABLE | PASS / Normal | 0.0002 | 0.0000 |
| hour_cos | 0.000313 | STABLE | PASS / Normal | 0.0092 | -0.0005 |
| hour_sin | 0.000122 | STABLE | PASS / Normal | -0.0013 | -0.0022 |
| day_of_week_sin | 0.000105 | STABLE | PASS / Normal | -0.0033 | -0.0013 |
| day_of_week_cos | 0.000101 | STABLE | PASS / Normal | -0.0052 | 0.0005 |

## Interpretation boundary

PSI is an early-warning indicator of distribution change. It does not prove that model accuracy has deteriorated, identify the cause of a shift, or determine whether the shift is harmful. Significant drift requires investigation, data-quality review, segment analysis, and performance evaluation when observed outcomes become available.
