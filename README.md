# Smart City Traffic Intelligence

## From Data Analytics to AI-Powered Mobility

This capstone develops an end-to-end traffic-intelligence solution using historical westbound I-94 traffic-volume data near Minneapolis–St Paul. The repository connects three stages of work:

1. **Part 1: Data Analytics** — SQL, statistics, probability and Power BI.
2. **Part 2: Python** — reproducible cleaning, feature engineering, visualisation and a command-line analytics application.
3. **Part 3: Machine Learning** — supervised and unsupervised learning, deep learning, explainability, experiment tracking, recommendations, deployment simulation, monitoring and responsible AI.

> **Responsible-use boundary:** This repository is an educational and supervised decision-support prototype. It is not a real-time navigation service, an accident-prediction system or a safety-critical traffic-control system.

---

## Dataset

The project uses the **Metro Interstate Traffic Volume** dataset from the UCI Machine Learning Repository.

- **Raw records:** 48,204
- **Raw variables:** 9, consisting of eight input features and the `traffic_volume` target
- **Unique timestamps:** 40,575
- **Historical coverage:** 2 October 2012 at 09:00 to 30 September 2018 at 23:00
- **Location:** Westbound I-94 near Minneapolis–St Paul, Minnesota
- **Inputs:** Holiday, temperature, rain, snow, cloud cover, weather category, weather description and timestamp
- **Target:** Hourly traffic volume

Dataset source: [UCI Metro Interstate Traffic Volume](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume)  
DOI: [10.24432/C5X60B](https://doi.org/10.24432/C5X60B)

---

## Repository structure

```text
Watson_smart_city_traffic_capstone/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/
│   └── processed/
├── part1_data_analytics/
│   ├── README.md
│   ├── notebooks/
│   ├── sql/
│   ├── powerbi/
│   └── reports/
├── part2_python/
│   ├── README.md
│   ├── notebooks/
│   ├── src/
│   ├── figures/
│   ├── logs/
│   └── reports/
└── part3_machine_learning/
    ├── README.md
    ├── notebooks/
    ├── src/
    ├── models/
    ├── metrics/
    ├── figures/
    ├── logs/
    ├── mlflow/
    ├── recommendation_system/
    ├── deployment/
    ├── monitoring/
    └── reports/
```

Refer to the README inside each part for its detailed structure and execution instructions.

---

## Part 1: Data Analytics

Part 1 establishes the analytical foundation of the project. It:

- inspects the raw CSV and data quality;
- distinguishes exact duplicates from repeated timestamps containing different weather observations;
- prepares time-related variables;
- loads the data into SQLite;
- analyses traffic patterns with SQL, statistics and probability;
- presents findings in Power BI and an analytical report.

### Headline finding

Across 40,575 unique hourly timestamps, traffic follows a strong commuting cycle, with low overnight demand and pronounced peak-period demand. Temperature alone has a weak positive linear relationship with traffic, so weather is treated as a supporting rather than primary planning signal.

### Main report

```text
part1_data_analytics/part1_data_analytics_insights.docx
part1_data_analytics/part1_data_analytics_insights.pdf
```

---

## Part 2: Python

Part 2 converts the analytical work into a logged and reproducible Python workflow. It:

- validates the source schema and values;
- removes 17 exact duplicate rows;
- standardises weather descriptions;
- converts repeated records into 40,575 timestamp-level observations;
- engineers calendar, weather, cyclical, scaled and congestion features;
- generates Matplotlib visualisations;
- provides a command-line application for traffic queries and travel-time guidance;
- records processing activity in console and file logs.

### Main report

```text
part2_python/part2_python_methodology_findings_report.docx
part2_python/part2_python_methodology_findings_report.pdf
```

---

## Part 3: Machine Learning

Part 3 builds and evaluates an integrated machine-learning and model-governance workflow.

### Supervised learning

The selected Random Forest regressor substantially outperformed linear regression on the held-out historical test data.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest Regressor | 241.618 | 403.424 | 0.958066 |
| Linear Regression | 825.867 | 1,052.034 | 0.714833 |

The classification workflow uses a synthetic `high_risk` proxy based on high or severe congestion together with severe or low-visibility weather. It is not an observed collision or accident outcome.

### Unsupervised learning

- K-means retained six descriptive traffic regimes with a silhouette score of `0.231628`.
- Association-rule mining found 141 congestion-focused rules before pruning and retained 41 non-redundant rules.
- Time of day and day type were strongly associated with historical congestion states.

### Deep learning

The LSTM forecasting experiment used a 24-hour lookback and outperformed persistence and 24-hour seasonal-naive baselines on its sequential test set.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| LSTM | 199.799 | 269.502 | 0.981475 |
| Persistence | 589.869 | 815.262 | 0.830473 |
| Seasonal naive, 24-hour | 578.777 | 1,048.321 | 0.719693 |

The LSTM and Random Forest results should not be compared as if they were the same task because the experiments use different framing and test observations.

### Explainability, MLOps and deployment

- SHAP provides global and local explanations for the saved tree models.
- MLflow records 11 runs across regression, classification, unsupervised learning, deep learning and explainability experiments.
- FastAPI serves the selected Random Forest regressor through a local deployment simulation.
- Automated API testing records five passing tests.
- The travel-timing recommendation system ranks historically lower-traffic windows for the represented corridor; it does not compare routes.

### Monitoring

The PSI monitoring simulation compares an earlier chronological reference window with a later comparison window representing simulated current data.

```text
Overall status: ALERT / Requires investigation
clouds_all PSI: 0.305068
Significant-drift threshold: 0.25
```

Seven other monitored features were stable. The alert is an early-warning indicator and does not by itself prove a decline in predictive performance.

### Main reports

```text
part3_machine_learning/part3_methodology_findings_report.docx
part3_machine_learning/part3_methodology_findings_report.pdf
part3_machine_learning/part3_responsible_AI_report.docx
part3_machine_learning/part3_responsible_AI_report.pdf
```

---

## Review notebooks

Part 3 includes eight review notebooks:

```text
01_supervised_model_review.ipynb
02_unsupervised_learning.ipynb
03_deep_learning_review.ipynb
04_explainable_ai_review.ipynb
05_mlflow_experiment_tracking.ipynb
06_recommendation_system_review.ipynb
07_deployment_simulation_review.ipynb
08_model_monitoring_review.ipynb
```

These notebooks review saved metrics, figures, models, logs and other project evidence. Follow the detailed execution instructions in `part3_machine_learning/README.md`.

---

## Installation

Create and activate a Python environment, then install the project dependencies from the repository root:

```powershell
python -m pip install -r requirements.txt
```

The FastAPI deployment simulation has a dedicated requirements file because the saved model requires a compatible scikit-learn environment:

```powershell
python -m pip install -r .\part3_machine_learning\deployment\requirements.txt
```

---

## Recommended review order

For assessment or repository review:

1. Read this root README.
2. Review `part1_data_analytics/README.md` and the Part 1 report.
3. Review `part2_python/README.md` and the Part 2 report.
4. Review `part3_machine_learning/README.md`.
5. Run or inspect Part 3 notebooks `01` through `08` in numerical order.
6. Review the Part 3 methodology-and-findings report.
7. Review the responsible-and-sustainable-AI report.

---

## Responsible and sustainable AI

The project documents the following limitations and controls:

- the data represents one historical westbound corridor;
- the classification target is a synthetic proxy, not an accident label;
- demographic fairness cannot be measured because protected demographic attributes are unavailable;
- model errors should be reviewed across time, weather, holiday and traffic conditions;
- real-world use would require named ownership, approval gates, monitoring, human oversight, incident handling and rollback controls;
- added model complexity should be retained only when it provides measurable value for the intended use case.

The full assessment is available in:

```text
part3_machine_learning/part3_responsible_AI_report.docx
part3_machine_learning/part3_responsible_AI_report.pdf
```

---

## Key limitations

- Historical data rather than a live traffic feed.
- One westbound I-94 corridor only.
- No alternate-route network.
- No live incidents, roadworks or special-event feed.
- Synthetic classification proxy rather than observed accident outcomes.
- Local deployment simulation rather than production infrastructure.
- PSI measures feature-distribution change, not confirmed model-performance deterioration.

---

## Author

`<<Lin Yongping Watson>>`

AI, ML and Data Science Capstone Project  
NUS School of Computing

---

## Dataset citation

Hogue, J. (2019). *Metro Interstate Traffic Volume* [Dataset]. UCI Machine Learning Repository. [https://doi.org/10.24432/C5X60B](https://doi.org/10.24432/C5X60B)
