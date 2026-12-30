# Project 04: First Machine Learning Classifier & Regressor

![Project 04 Screenshot](screenshot.png)

## Requirements Covered
- Stratified train/test split (80/20)
- Scikit-Learn Pipelines with preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`)
- **Classification:** Decision Tree, Logistic Regression, and Random Forest (Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix)
- **Regression:** Linear Regression and Decision Tree Regressor (MSE, RMSE, MAE, R²)
- Serialization with `joblib` and automatic handoff to Project 05 Streamlit Web App

## Run
```powershell
py ml_classifier.py
```

## Outputs (`outputs/`)
- `survival_classifier.joblib`
- `house_price_regressor.joblib`
- `evaluation_metrics.json`
- `01_classification_confusion_matrix.png`
- `02_house_price_regression.png`
- `ml_report.md`
