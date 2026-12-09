# LSTM Traffic-Forecasting Interpretation

The model uses a 24-observation lookback window to predict the next traffic volume.
Training completed after 21 epoch(s), with early stopping based on validation loss.

## Chronological partitions

- Train: 28,402 rows from 2012-10-02 09:00:00 to 2017-05-10 04:00:00.
- Validation: 6,086 rows from 2017-05-10 05:00:00 to 2018-01-19 14:00:00.
- Test: 6,087 rows from 2018-01-19 15:00:00 to 2018-09-30 23:00:00.

## Test metrics

- LSTM: MAE 199.80, RMSE 269.50, R² 0.9815.
- Persistence: MAE 589.87, RMSE 815.26, R² 0.8305.
- LSTM MAE change versus persistence: 66.1% improvement.

## Features

traffic_volume, temp_celsius, rain_1h, snow_1h, clouds_all, hour_sin, hour_cos, day_of_week_sin, day_of_week_cos, is_weekend, is_holiday, is_low_visibility, is_severe_weather, has_precipitation

## Limitations

The evaluation uses a later chronological holdout and does not demonstrate performance on other roads or future data regimes. The model describes predictive associations and does not establish causality. Retraining must refit scalers using training data only.
