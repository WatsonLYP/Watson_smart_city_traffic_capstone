# Feature-Distribution Drift Monitoring

This folder implements the Part 3 model-monitoring and alerting simulation for the Smart City Traffic Intelligence capstone.

## Purpose

The monitoring workflow compares an earlier chronological reference window with a later current window and calculates the Population Stability Index (PSI) for selected numeric model features. It then reports:

```text
PASS / Normal
```

or:

```text
ALERT / Requires investigation
```

The current saved result is **ALERT / Requires investigation** because `clouds_all` has PSI `0.305068`, above the configured significant-drift threshold of `0.25`. Seven other monitored features are stable.

## Files

```text
part3_machine_learning/
├── monitoring/
│   ├── monitor_drift.py
│   └── README.md
├── notebooks/
│   └── 08_model_monitoring_review.ipynb
├── metrics/
│   └── monitoring_report.csv
├── reports/
│   └── monitoring_summary.md
├── figures/
│   └── feature_drift_psi.png
└── logs/
    └── monitoring.log
```

## Monitored features

The completed run monitored:

```text
temp_celsius
rain_1h
snow_1h
clouds_all
hour_sin
hour_cos
day_of_week_sin
day_of_week_cos
```

These are numeric features used by the deployed traffic-volume regression model.

## Monitoring windows

The script sorts `model_data.csv` chronologically and uses a non-overlapping split.

The saved run contains:

```text
Reference rows:   24,345
Reference period: 2012-10-02 09:00 to 2016-11-20 05:00
Current rows:     16,230
Current period:   2016-11-20 06:00 to 2018-09-30 23:00
```

The later window simulates newly observed data. This is a monitoring simulation using historical data, not a live production stream.

## PSI method

For each feature, the script:

1. derives quantile bins from the reference window;
2. removes duplicate bin boundaries caused by tied values;
3. extends the outer bin boundaries to negative and positive infinity;
4. applies the same boundaries to the current window;
5. calculates the reference and current share in each bin;
6. smooths empty-bin proportions with a small epsilon;
7. calculates:

```text
PSI = sum((current_share - reference_share) * ln(current_share / reference_share))
```

The requested number of bins is ten. A feature may have fewer effective bins when repeated values collapse quantile boundaries. In the completed run, `clouds_all` used seven effective bins.

## Alerting policy

```text
PSI < 0.10          STABLE
0.10 <= PSI < 0.25  MODERATE
PSI >= 0.25         SIGNIFICANT
```

The overall rule is:

```text
No SIGNIFICANT features       -> PASS / Normal
At least one SIGNIFICANT PSI  -> ALERT / Requires investigation
```

A moderate feature remains `PASS / Normal` under the current overall policy but is retained for review.

## Current result

| Feature | PSI | Level | Feature status |
|---|---:|---|---|
| `clouds_all` | 0.305068 | SIGNIFICANT | ALERT / Requires investigation |
| `temp_celsius` | 0.015742 | STABLE | PASS / Normal |
| `rain_1h` | 0.014704 | STABLE | PASS / Normal |
| `snow_1h` | 0.004902 | STABLE | PASS / Normal |
| `hour_cos` | 0.000313 | STABLE | PASS / Normal |
| `hour_sin` | 0.000122 | STABLE | PASS / Normal |
| `day_of_week_sin` | 0.000105 | STABLE | PASS / Normal |
| `day_of_week_cos` | 0.000101 | STABLE | PASS / Normal |

Average cloud cover changed from approximately `44.87` to `43.19`, while the maximum absolute bin-share movement was approximately `0.1177`. The modest change in the mean alongside a significant PSI illustrates why distribution-shape monitoring can reveal changes that a mean-only comparison may miss.

## Run the monitor

From the repository root:

```powershell
python .\part3_machine_learning\monitoring\monitor_drift.py `
  --features `
    temp_celsius `
    rain_1h `
    snow_1h `
    clouds_all `
    hour_sin `
    hour_cos `
    day_of_week_sin `
    day_of_week_cos
```

The script saves:

```text
metrics/monitoring_report.csv
reports/monitoring_summary.md
figures/feature_drift_psi.png
logs/monitoring.log
```

## CLI options

```text
--input                input feature dataset
--output               detailed monitoring CSV
--summary              Markdown monitoring summary
--figure               PSI chart
--log-file             monitoring log
--features             numeric features to monitor
--reference-fraction   chronological reference fraction
--bins                 requested reference quantile bins
--minimum-window-rows  minimum observations in each window
--debug                 enable DEBUG logging
```

## Investigation response

The current alert should trigger review rather than automatic retraining:

1. verify cloud-cover units, missing-value handling, and upstream processing;
2. inspect the reference and current cloud-cover bin proportions;
3. review weather and seasonal composition across the two periods;
4. check whether cloud-related encodings changed consistently;
5. compare recent prediction errors when current-window outcomes are available;
6. document whether the change is expected, benign, or operationally material;
7. retrain or revise controls only after the investigation supports that action.

## Interpretation boundary

PSI is an early-warning measure of feature-distribution change. It does not prove that model accuracy has deteriorated, identify the cause of the shift, or determine whether the shift is harmful. A stable PSI also does not rule out concept drift or changes in feature relationships.

The monitoring result applies only to the selected historical windows, features, binning method, and thresholds. The thresholds are operational rules for this capstone simulation rather than universal guarantees.

## Review notebook

Run:

```text
part3_machine_learning/notebooks/08_model_monitoring_review.ipynb
```

The notebook validates the monitoring evidence, analyses the alert driver, displays the PSI figure, audits the alerting policy and log, and explains the recommended governance response.
