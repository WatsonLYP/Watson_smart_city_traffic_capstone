# Travel-Timing Recommendation System

This folder implements Task 5 of Part 3 for the Smart City Traffic Intelligence capstone. Because the dataset represents one westbound I-94 corridor, the system recommends **when to travel**, not which route to take.

## Assignment alignment

The recommendation workflow:

- identifies historically lower-traffic periods;
- supports weekday, weekend, month, weather, and holiday context filters;
- recommends one-hour travel windows;
- generates plain-language guidance;
- retains the number of supporting historical observations;
- states that its output is historical guidance rather than real-time navigation.

## Files

```text
part3_machine_learning/
├── recommendation_system/
│   ├── recommend_travel_window.py
│   └── README.md
├── notebooks/
│   └── 06_recommendation_system_review.ipynb
├── metrics/
│   ├── recommendation_windows.csv
│   └── recommendation_windows_holidays.csv
├── reports/
│   ├── recommendation_examples.md
│   └── recommendation_examples_holidays.md
└── logs/
    ├── recommendation_system.log
    └── recommendation_system_holidays.log
```

The files without a suffix are the primary weekday, non-holiday scenario. Files ending in `_holidays` are the supplementary holiday-only scenario.

## Method

The script loads `part3_machine_learning/data/model_data.csv`, applies the requested context, and summarises traffic volume by hour. A candidate hour is eligible only when it meets the minimum-observation threshold.

Eligible one-hour windows are ranked by:

1. lower average traffic volume;
2. lower High/Severe congestion rate;
3. lower traffic-volume standard deviation;
4. earlier hour as a deterministic final tie-breaker.

For every selected window, the output retains:

- rank and time window;
- observation count;
- average and median traffic volume;
- standard deviation;
- 25th and 75th percentiles;
- historical High/Severe congestion rate;
- a plain-language recommendation;
- an interpretation boundary.

## Primary scenario

The assessor-facing output uses ordinary weekdays and excludes holidays:

```powershell
python .\part3_machine_learning\recommendation_system\recommend_travel_window.py `
  --day-type weekday `
  --holiday exclude `
  --top-n 3 `
  --min-observations 30
```

This produces:

```text
metrics/recommendation_windows.csv
reports/recommendation_examples.md
logs/recommendation_system.log
```

## Supplementary holiday scenario

The holiday-only scenario tests the system under a narrower context:

```powershell
python .\part3_machine_learning\recommendation_system\recommend_travel_window.py `
  --day-type all `
  --holiday only `
  --top-n 3 `
  --min-observations 5
```

After running it, preserve the generated files as:

```text
metrics/recommendation_windows_holidays.csv
reports/recommendation_examples_holidays.md
logs/recommendation_system_holidays.log
```

The lower threshold is used only for the narrower holiday subset. The output retains observation counts so the smaller evidence base remains visible.

## Optional contextual runs

### Weekend, non-holiday

```powershell
python .\part3_machine_learning\recommendation_system\recommend_travel_window.py `
  --day-type weekend `
  --holiday exclude `
  --top-n 3 `
  --min-observations 30 `
  --output .\part3_machine_learning\metrics\recommendation_windows_weekend.csv `
  --report .\part3_machine_learning\reports\recommendation_examples_weekend.md `
  --log-file .\part3_machine_learning\logs\recommendation_system_weekend.log
```

### Weekday with clear weather

```powershell
python .\part3_machine_learning\recommendation_system\recommend_travel_window.py `
  --day-type weekday `
  --weather clear `
  --holiday exclude `
  --top-n 3 `
  --min-observations 30 `
  --output .\part3_machine_learning\metrics\recommendation_windows_weekday_clear.csv `
  --report .\part3_machine_learning\reports\recommendation_examples_weekday_clear.md `
  --log-file .\part3_machine_learning\logs\recommendation_system_weekday_clear.log
```

## CLI options

```text
--day-type          weekday, weekend, or all
--month             optional month from 1 to 12
--weather           optional encoded weather category
--holiday           exclude, include, only, or all
--top-n             number of windows to return, from 1 to 24
--min-observations  minimum evidence required for an hourly candidate
--input             input CSV path
--output            recommendation CSV path
--report            Markdown report path
--log-file          log path
--debug             enable DEBUG-level logging
```

Expected weather labels depend on the encoded columns in the input data and may include `clear`, `clouds`, `drizzle`, `fog`, `haze`, `mist`, `rain`, `smoke`, `snow`, `squall`, and `thunderstorm`.

## Logging

The module uses `logging.getLogger(__name__)`. The entry point writes to both the console and a log file with timestamp, level, module, and message. Normal milestones use `INFO`; recoverable sample-size exclusions use `WARNING`; failures use `ERROR` with traceback details.

`print()` is used only for the recommendations intended for the command-line user.

## Interpretation boundary

The results summarise historical hourly patterns for one westbound I-94 corridor. They are:

- travel-timing guidance rather than route selection;
- not real-time traffic information;
- not a guarantee of future traffic conditions;
- not adjusted for unrecorded incidents, roadworks, special events, or current disruptions.

Weather-filtered and holiday-only contexts can have fewer observations. Observation counts and the minimum-sample rule are retained to make that limitation visible.

## Review notebook

Run:

```text
part3_machine_learning/notebooks/06_recommendation_system_review.ipynb
```

The notebook validates both saved scenarios, compares their recommendation windows and sample sizes, audits the reports and logs, and explains the system's value and limitations.
