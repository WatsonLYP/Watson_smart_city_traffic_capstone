# Part 3: Machine Learning
## Smart City Traffic Intelligence

This folder contains the machine-learning, explainability, MLOps, recommendation, deployment, monitoring, and responsible-AI components of the Smart City Traffic Intelligence capstone.

The project uses the UCI Metro Interstate Traffic Volume dataset, which contains 48,204 raw records describing westbound I-94 traffic near Minneapolis–St Paul, together with weather and holiday information from 2012 to 2018. After consolidating repeated timestamps, the modelling workflow uses 40,575 timestamp-level observations spanning 2 October 2012 at 09:00 to 30 September 2018 at 23:00.

> **Responsible-use boundary:** This is an educational and supervised decision-support prototype. It is not a real-time traffic service, route-navigation system, accident-prediction system, or safety-critical operational tool.

---

## Project objectives

Part 3 extends the cleaned and engineered data from Parts 1 and 2 to:

- predict hourly traffic volume;
- demonstrate binary classification using a transparent synthetic proxy label;
- discover traffic-pattern clusters and association rules;
- compare deep-learning forecasting with simpler baselines;
- explain tree-model predictions with SHAP;
- track experiments and model versions with MLflow;
- recommend historically lower-traffic travel windows;
- simulate model deployment through FastAPI;
- monitor feature-distribution drift with PSI;
- evaluate bias, fairness, governance, and sustainability.

---

## Headline results

### Regression

The Random Forest regressor is the selected traffic-volume model.

| Metric | Result |
|---|---:|
| MAE | 241.618 vehicles |
| RMSE | 403.424 vehicles |
| R² | 0.958066 |
| Training rows | 32,460 |
| Test rows | 8,115 |

The regression results describe held-out historical performance for the represented corridor. They do not guarantee future or real-time accuracy.

### Classification

The classification workflow uses a synthetic `high_risk` proxy derived from congestion and severe or low-visibility weather conditions.

> **Mandatory disclosure:** `high_risk` is not an observed crash, collision, or accident outcome. Classification performance demonstrates the workflow and the proxy-construction rule, not real accident-prediction capability.

### Recommendation system

The recommendation component ranks historically lower-traffic **travel times**, not alternate routes. The dataset contains one westbound corridor and therefore cannot perform route comparison.

### Deployment simulation

The saved Random Forest model is served locally through FastAPI with:

```text
GET  /
GET  /health
GET  /model-info
POST /predict/traffic-volume
```

The deployment validates a fixed 24-feature input contract, reports compatible scikit-learn versions, returns structured prediction responses, and logs model-loading and prediction events.

### Drift monitoring

The PSI monitoring simulation returned:

```text
ALERT / Requires investigation
```

The alert is driven by:

```text
clouds_all PSI = 0.305068
```

Seven other monitored features were stable. The alert indicates a change in the cloud-cover distribution between the chronological windows. It does not prove that model performance deteriorated.

---

## Repository structure

```text
part3_machine_learning/
├── README.md
├── part3_responsible_AI_report.docx
├── part3_responsible_AI_report.pdf
├── data/
│   └── model_data.csv
├── deployment/
│   ├── __init__.py
│   ├── app.py
│   ├── feature_builder.py
│   ├── schemas.py
│   ├── test_app.py
│   ├── requirements.txt
│   ├── README.md
│   ├── test_results.txt
│   └── screenshots/
├── figures/
│   └── feature_drift_psi.png
├── logs/
│   ├── regression_training.log
│   ├── classification_training.log
│   ├── lstm_training.log
│   ├── deployment_api.log
│   └── monitoring.log
├── metrics/
│   ├── regression_metrics.csv
│   ├── classification_metrics.csv
│   ├── lstm_metrics.csv
│   └── monitoring_report.csv
├── models/
│   ├── random_forest_regressor.joblib
│   └── other saved model artifacts
├── monitoring/
│   ├── monitor_drift.py
│   └── README.md
├── notebooks/
│   ├── 01_supervised_model_review.ipynb
│   ├── 02_unsupervised_learning.ipynb
│   ├── 03_deep_learning_review.ipynb
│   ├── 04_explainable_ai_review.ipynb
│   ├── 05_mlflow_experiment_tracking.ipynb
│   ├── 06_recommendation_system_review.ipynb
│   ├── 07_deployment_simulation_review.ipynb
│   └── 08_model_monitoring_review.ipynb
├── reports/
│   └── monitoring_summary.md
└── scripts/
    ├── prepare_model_data.py
    ├── train_regression.py
    ├── train_classification.py
    ├── kmeans_clustering.py
    ├── association_rules.py
    ├── train_lstm.py
    ├── explain_tree_models.py
    ├── track_experiments_sqlite.py
    └── recommend_travel_window.py
```

Some generated outputs may vary slightly depending on the final repository organisation. The paths used by scripts are repository-relative rather than personal absolute paths.

---

## Notebook inventory

| Notebook | Purpose |
|---|---|
| `01_supervised_model_review.ipynb` | Reviews regression and proxy-label classification results. |
| `02_unsupervised_learning.ipynb` | Reviews clustering and association-rule findings. |
| `03_deep_learning_review.ipynb` | Reviews LSTM forecasting and baseline comparison. |
| `04_explainable_ai_review.ipynb` | Reviews global and local SHAP explanations. |
| `05_mlflow_experiment_tracking.ipynb` | Reviews experiment tracking and model-version evidence. |
| `06_recommendation_system_review.ipynb` | Reviews lower-traffic travel-window recommendations. |
| `07_deployment_simulation_review.ipynb` | Audits FastAPI deployment, tests, screenshots, and model compatibility. |
| `08_model_monitoring_review.ipynb` | Audits PSI drift results and the alert response. |

Run the notebooks in numerical order after generating their prerequisite artifacts.

---

## Environment setup

### Main modelling environment

Use the existing project environment if it already contains the required packages. A typical setup includes:

```powershell
python -m pip install pandas numpy matplotlib scikit-learn joblib `
  mlflow shap tensorflow mlxtend jupyter
```

Package versions should be recorded in the final environment file used for submission.

### Deployment environment

The saved Random Forest model was created with scikit-learn 1.7.2. Use the dedicated deployment requirements:

```powershell
conda create -n traffic-api python=3.12 -y
conda activate traffic-api
python -m pip install -r .\part3_machine_learning\deployment\requirements.txt
```

Do not load joblib or pickle artifacts from untrusted sources.

---

## Recommended execution order

Run commands from the repository root.

### 1. Prepare modelling data

```powershell
python .\part3_machine_learning\scripts\prepare_model_data.py
```

### 2. Train supervised models

```powershell
python .\part3_machine_learning\scripts\train_regression.py
python .\part3_machine_learning\scripts\train_classification.py
```

### 3. Run unsupervised learning

```powershell
python .\part3_machine_learning\scripts\kmeans_clustering.py
python .\part3_machine_learning\scripts\association_rules.py
```

### 4. Train and evaluate the LSTM

```powershell
python .\part3_machine_learning\scripts\train_lstm.py
```

### 5. Generate explainability artifacts

```powershell
python .\part3_machine_learning\scripts\explain_tree_models.py
```

### 6. Track experiments

```powershell
python .\part3_machine_learning\scripts\track_experiments_sqlite.py
```

### 7. Generate travel-window recommendations

```powershell
python .\part3_machine_learning\scripts\recommend_travel_window.py
```

### 8. Test deployment

```powershell
conda activate traffic-api
python -m pytest .\part3_machine_learning\deployment\test_app.py -v
```

Start the API:

```powershell
python -m uvicorn part3_machine_learning.deployment.app:app `
  --reload --host 127.0.0.1 --port 8000
```

Open the local Swagger documentation at `http://127.0.0.1:8000/docs`.

### 9. Run drift monitoring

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

### 10. Run review notebooks

Open Jupyter and run all notebooks from `01` to `08` from top to bottom.

---

## Model deployment API

### Example request

```json
{
  "month": 6,
  "day_of_week": 2,
  "hour": 10,
  "is_holiday": false,
  "temp_celsius": 22.5,
  "rain_1h": 0.0,
  "snow_1h": 0.0,
  "clouds_all": 20.0,
  "weather": "clear"
}
```

The API derives cyclical calendar features, weekend status, precipitation status, and one-hot weather features before applying the saved 24-feature model contract.

---

## Monitoring policy

The drift-monitoring script uses reference-derived quantile bins and applies the same boundaries to the later current window.

```text
PSI < 0.10          STABLE
0.10 <= PSI < 0.25  MODERATE
PSI >= 0.25         SIGNIFICANT
```

The overall rule is:

```text
No significant features       -> PASS / Normal
At least one significant PSI  -> ALERT / Requires investigation
```

An alert triggers investigation of data quality, bin-level changes, seasonality, related features, and prediction error when observed outcomes are available. It does not trigger automatic retraining.

---

## Responsible and sustainable AI

The responsible-AI assessment is saved as:

```text
part3_responsible_AI_report.docx
part3_responsible_AI_report.pdf
```

Key conclusions include:

- the raw dataset contains 48,204 records but 40,575 unique timestamp-level observations;
- the data represents one historical westbound corridor;
- the proxy classifier does not predict actual accidents;
- demographic fairness cannot be measured because protected demographic attributes are absent;
- operational error should be reviewed across day type, holiday status, time, weather, season, and traffic level;
- the current `clouds_all` drift alert requires investigation;
- real-world use requires named ownership, approval gates, monitoring, human oversight, incident handling, and rollback controls;
- model complexity and retraining frequency should be justified by measurable benefit.

---

## Known limitations

- One westbound I-94 corridor only.
- Historical rather than live traffic and weather data.
- No alternate-route network.
- No incident, roadworks, or live-event feed.
- No demographic fields for demographic fairness measurement.
- Synthetic classification proxy rather than observed accident outcomes.
- Recommendations are historical travel-time estimates, not guarantees.
- PSI measures distribution shift, not confirmed performance deterioration.
- The deployment is a local simulation without production authentication, scaling, or security hardening.

---

## Key deliverables

- Executed notebooks `01` through `08`.
- Saved regression, classification, clustering, rule-mining, LSTM, SHAP, recommendation, deployment, and monitoring artifacts.
- FastAPI scripts, tests, logs, and screenshots.
- Drift-monitoring report, summary, chart, and log.
- `part3_responsible_AI_report.docx` and `.pdf`.
- This Part 3 README.

---

## Dataset attribution

Hogue, J. (2019). *Metro Interstate Traffic Volume* [Dataset]. UCI Machine Learning Repository. DOI: `10.24432/C5X60B`.

The UCI dataset is licensed under Creative Commons Attribution 4.0 International.

---

## Final responsible-use statement

This repository demonstrates an end-to-end educational machine-learning workflow. Outputs must be interpreted within the represented data, corridor, historical period, proxy definitions, and monitoring evidence. Broader or safety-critical use requires representative data, real outcome validation, external and temporal evaluation, security review, formal governance, and continuing human oversight.
