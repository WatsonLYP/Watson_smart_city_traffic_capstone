# FastAPI Deployment Simulation

This folder implements the Part 3 deployment mock-up by serving the saved `random_forest_regressor.joblib` model through FastAPI. The API accepts understandable calendar and weather inputs, constructs the exact 24 engineered features expected by the fitted estimator, and returns a predicted traffic volume.

## Files

```text
deployment/
├── __init__.py
├── app.py
├── schemas.py
├── feature_builder.py
├── test_app.py
├── requirements.txt
└── README.md
```

## Model contract

The trusted local saved model is expected at:

```text
part3_machine_learning/models/random_forest_regressor.joblib
```

The fitted estimator must expose `feature_names_in_` in this exact order:

```text
month, is_weekend, is_holiday, hour_sin, hour_cos,
day_of_week_sin, day_of_week_cos, temp_celsius, rain_1h, snow_1h,
clouds_all, has_precipitation, weather_condition_count, weather_clear,
weather_clouds, weather_drizzle, weather_fog, weather_haze, weather_mist,
weather_rain, weather_smoke, weather_snow, weather_squall,
weather_thunderstorm
```

The API refuses to serve a model whose feature names or order do not match this contract.

## Environment

The model was saved with scikit-learn 1.7.2. Use a matching environment because cross-version loading of pickle/joblib estimators is unsupported by scikit-learn.

```powershell
conda create -n traffic-api python=3.12 -y
conda activate traffic-api
python -m pip install -r .\part3_machine_learning\deployment\requirements.txt
```

## Start the API

Run from the repository root:

```powershell
python -m uvicorn part3_machine_learning.deployment.app:app --reload --host 127.0.0.1 --port 8000
```

Open the interactive Swagger documentation at [local API documentation](http://127.0.0.1:8000/docs).

## Endpoints

```text
GET  /
GET  /health
GET  /model-info
POST /predict/traffic-volume
```

### Example prediction request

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

`day_of_week` uses Monday=0 through Sunday=6. `is_weekend` and cyclical features are computed by the API. The weather value is converted into one of the model's one-hot weather features.

## Tests

```powershell
python -m pytest .\part3_machine_learning\deployment\test_app.py -v
```

The tests use a deterministic dummy estimator so API validation can be tested independently of the saved joblib file. Before final submission, also start the API with the actual saved model and execute one request through `/docs`.

## Logs

The API writes milestones and prediction events to:

```text
part3_machine_learning/logs/deployment_api.log
```

## Security and interpretation boundaries

- The API loads only the trusted local project model. Do not load untrusted pickle or joblib files.
- The service is a local deployment simulation, not a production system.
- The model represents one historical westbound I-94 corridor.
- The prediction is not real-time traffic information, navigation advice, or a guarantee of future traffic conditions.
- Live incidents, roadworks, events, and current traffic feeds are not included.
