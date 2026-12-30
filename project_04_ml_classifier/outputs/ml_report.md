# Project 04: Supervised Machine Learning Report

## Part A — Classification (Titanic Survival Prediction)
- **Train / Test Split:** 627 / 157 (80/20 stratified)
- **Best Model:** **Logistic Regression** (saved as `survival_classifier.joblib`)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Decision Tree | 0.8025 | 0.7931 | 0.7077 | 0.7480 | 0.8522 |
| Logistic Regression | 0.8280 | 0.7969 | 0.7846 | 0.7907 | 0.8909 |
| Random Forest | 0.8280 | 0.8800 | 0.6769 | 0.7652 | 0.8889 |

## Part B — Regression (House Price Prediction)
- **Train / Test Split:** 960 / 240 (80/20)
- **Best Model:** **Linear Regression** (saved as `house_price_regressor.joblib`)

| Model | MSE | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
| Linear Regression | 709,426,387.37 | $26,635.06 | $20,757.33 | 0.9552 |
| Decision Tree Regressor | 3,606,337,659.65 | $60,052.79 | $48,332.54 | 0.7723 |
