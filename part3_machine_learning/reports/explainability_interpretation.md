# Explainable-AI Interpretation

SHAP explanations were generated for the saved tree regression and classification models using a reproducible training-background sample and test explanation sample.

## Regression

- Model: RandomForestRegressor from `random_forest_regressor.joblib`.
- Explained rows: 500; background rows: 200.
- Highest global mean absolute SHAP feature: `hour_cos` (1628.114421).
- Local explanation reconstruction difference: 0.00167700.

## Classification

- Model: RandomForestClassifier from `random_forest_classifier.joblib`.
- Explained rows: 500; background rows: 200.
- Highest global mean absolute SHAP feature: `hour_cos` (0.103906).
- Local explanation reconstruction difference: 0.00003033.

## Interpretation boundary

SHAP values explain how the fitted models allocated prediction differences relative to their background values under the selected explainer assumptions. They do not establish causal relationships. The classification target `high_risk` is a synthetic project proxy and is not an observed collision or safety outcome.
