# Smart City Traffic Intelligence — Part 2 Python

Part 2 develops a reproducible Python workflow for cleaning, validating, engineering, visualising, and querying the Metro Interstate Traffic Volume dataset. The workflow builds on the timestamp and data-quality decisions established in Part 1.

## Project objectives

The Part 2 workflow:

- loads and validates the raw traffic CSV;
- removes exact duplicate records;
- standardises categorical weather values;
- detects and imputes impossible sensor values;
- converts cleaned weather records into one row per timestamp;
- creates time, weather, cyclical, scaled, and congestion features;
- saves four Matplotlib figures and written interpretations;
- provides a command-line application for traffic queries and travel-time recommendations;
- records processing activity through levelled console and file logging.

## Project structure

```text
Watson_smart_city_traffic_capstone/
├── data/
│   ├── raw/
│   │   └── Metro_Interstate_Traffic_Volume.csv
│   └── processed/
│       ├── metro_traffic_cleaned.csv
│       └── metro_traffic_features.csv
│
└── part2_python/
    ├── pipeline.py
    ├── feature_engineering.py
    ├── visualizations.py
    ├── README.md
    ├── part2_python_methodology_findings_report.docx
    ├── part2_python_methodology_findings_report.pdf
    ├── logs/
    │   ├── pipeline.log
    │   ├── feature_engineering.log
    │   ├── visualizations.log
    │   └── traffic_cli.log
    ├── figures/
    │   ├── 01_average_traffic_by_hour.png
    │   ├── 02_weekday_weekend_by_hour.png
    │   ├── 03_temperature_vs_traffic.png
    │   ├── 04_congestion_category_distribution.png
    │   └── interpretations.md
    └── cli_app/
        └── traffic_cli.py
```

## Requirements

The scripts require Python and these packages:

```text
pandas
numpy
matplotlib
```

### Recommended Windows PowerShell setup

Run from the repository root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install pandas numpy matplotlib
```

Exclude the local `.venv/` directory from Git.

## Run the workflow

Run all commands from the repository root.

### 1. Clean and validate the raw data

```powershell
python .\part2_python\pipeline.py
```

Debug mode:

```powershell
python .\part2_python\pipeline.py --debug
```

Inputs and outputs:

```text
Input:  data/raw/Metro_Interstate_Traffic_Volume.csv
Output: data/processed/metro_traffic_cleaned.csv
Log:    part2_python/logs/pipeline.log
```

The cleaning pipeline:

- validates the expected nine-column schema;
- parses and validates `date_time`;
- validates numerical fields;
- removes 17 exact duplicate rows;
- standardises `weather_main` and `weather_description`;
- encodes null holiday values as `Non-Holiday`;
- imputes 10 non-positive Kelvin temperatures using valid monthly medians;
- imputes one implausible rainfall value using its valid monthly median;
- validates the cleaned output before saving it.

Expected cleaned shape:

```text
48,187 rows × 9 columns
```

### 2. Engineer timestamp-level features

```powershell
python .\part2_python\feature_engineering.py
```

Debug mode:

```powershell
python .\part2_python\feature_engineering.py --debug
```

Inputs and outputs:

```text
Input:  data/processed/metro_traffic_cleaned.csv
Output: data/processed/metro_traffic_features.csv
Log:    part2_python/logs/feature_engineering.log
```

The feature-engineering stage consolidates cleaned weather records to one row per timestamp and creates:

- `hour`, `day_of_week`, `is_weekend`, and holiday features;
- cyclical hour and day-of-week encodings;
- 11 binary weather-category columns;
- low-visibility, severe-weather, precipitation, and condition-count indicators;
- temperature in Celsius;
- min-max versions of temperature, rainfall, snowfall, and cloud cover;
- a quartile-based `congestion_category` target.

Expected feature shape:

```text
40,575 rows × 39 columns
```

### Congestion target logic

Traffic volume quartiles define four ordered categories:

```text
traffic_volume <= Q1        Low
Q1 < traffic_volume <= Q2   Medium
Q2 < traffic_volume <= Q3   High
traffic_volume > Q3         Severe
```

Observed thresholds:

```text
Q1 = 1,248.50
Q2 = 3,427.00
Q3 = 4,952.00
```

The resulting categories contain approximately one quarter of the timestamp observations each.

### 3. Generate Matplotlib figures

```powershell
python .\part2_python\visualizations.py
```

Debug mode:

```powershell
python .\part2_python\visualizations.py --debug
```

Inputs and outputs:

```text
Input:   data/processed/metro_traffic_features.csv
Figures: part2_python/figures/
Log:     part2_python/logs/visualizations.log
```

The script saves:

1. average traffic volume by hour;
2. weekday and weekend hourly profiles;
3. temperature versus traffic with a fitted trend line;
4. congestion-category distribution.

Short interpretations are saved to:

```text
part2_python/figures/interpretations.md
```

### 4. Use the traffic analytics CLI

Show application help:

```powershell
python .\part2_python\cli_app\traffic_cli.py --help
```

#### Look up an exact timestamp

```powershell
python .\part2_python\cli_app\traffic_cli.py lookup "2017-09-04 08:00:00"
```

#### List high-traffic observations

```powershell
python .\part2_python\cli_app\traffic_cli.py high-traffic --limit 5
```

Use a custom threshold:

```powershell
python .\part2_python\cli_app\traffic_cli.py high-traffic --limit 5 --minimum 6000
```

#### Compare weekday and weekend traffic

```powershell
python .\part2_python\cli_app\traffic_cli.py compare-day-type
```

#### Recommend lower-traffic travel hours

```powershell
python .\part2_python\cli_app\traffic_cli.py recommend --day-type weekday --top 3
```

```powershell
python .\part2_python\cli_app\traffic_cli.py recommend --day-type weekend --top 3
```

#### Summarise a weather condition

```powershell
python .\part2_python\cli_app\traffic_cli.py weather-summary --condition Rain
```

#### Test invalid input handling

```powershell
python .\part2_python\cli_app\traffic_cli.py lookup "not-a-date"
```

CLI query results are printed for the user. Commands and command-specific arguments are logged to:

```text
part2_python/logs/traffic_cli.log
```

Repository-relative paths are used in the sample log so local user-directory paths are not disclosed.

## Logging configuration

Every Python module creates a named logger with:

```python
logging.getLogger(__name__)
```

Each executable script configures console and file handlers. Log entries contain:

```text
Timestamp | Log level | Module name | Message
```

Logging levels are used as follows:

- `DEBUG`: intermediate calculations used for troubleshooting, including monthly medians, scaling limits, quartiles, regression coefficients, and summary values;
- `INFO`: normal milestones, successful loads, dataset shapes, completed transformations, saved files, figures, and CLI commands;
- `WARNING`: recoverable data-quality actions, including removed duplicates, categorical modifications, and imputed readings;
- `ERROR`: failures that prevent a script or command from completing as requested.

Normal runs omit DEBUG messages. Use `--debug` when detailed diagnostics are required.

Logs are stored in:

```text
part2_python/logs/
```

The cleaning, feature-engineering, and visualisation logs use overwrite mode so each file represents the latest full run. The CLI log uses append mode so multiple command tests form one activity trail.

## Key findings

The generated analysis shows:

- average traffic peaks at 16:00 at approximately 5,708.61 vehicles;
- the lowest hourly average occurs at 03:00 at approximately 373.21 vehicles;
- weekday average traffic is about 3,557.44 vehicles, compared with 2,623.93 on weekends;
- temperature has a weak positive relationship with traffic, with a timestamp-level Pearson correlation of approximately 0.1395;
- the quartile-based congestion target is intentionally balanced across Low, Medium, High, and Severe categories.

These results suggest that time of day and day type are stronger operational signals than temperature alone.

## Data-quality and modelling notes

- Exact duplicates are removed, but different weather descriptions recorded at the same timestamp are preserved before timestamp consolidation.
- Binary weather columns allow multiple weather conditions to be retained for one timestamp.
- Holiday labels are propagated from their source record to all records on the same holiday date.
- The Part 2 min-max columns are suitable for workflow demonstration and exploratory analysis. Part 3 model evaluation should fit scaling and other preprocessing on training data only to avoid information leakage.
- CLI recommendations use historical averages and are not live traffic forecasts.
- Relationships in the analysis are observational and should not be interpreted as causal effects.

## Reproducibility check

A complete run should produce:

```text
48,204 raw rows
48,187 cleaned weather records
40,575 timestamp-level feature rows
4 saved PNG figures
5 supported CLI query types
4 log files in part2_python/logs/
```

Run the components in this order:

```powershell
python .\part2_python\pipeline.py
python .\part2_python\feature_engineering.py
python .\part2_python\visualizations.py
python .\part2_python\cli_app\traffic_cli.py --help
```

Confirm the log folder:

```powershell
Get-ChildItem .\part2_python\logs
```

Expected files:

```text
pipeline.log
feature_engineering.log
visualizations.log
traffic_cli.log
```
