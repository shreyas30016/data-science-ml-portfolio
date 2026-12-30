"""
Project 04: First Machine Learning Classifier & Regressor
-------------------------------------------------------
Covers the full supervised ML pipeline using Scikit-Learn:
- Part A (Classification): Titanic Survival prediction
    * Decision Tree Classifier (plus Logistic Regression & Random Forest comparison)
    * Train/test split (80/20 stratified)
    * Metrics: Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix
    * Saved via joblib for Project 05 Streamlit app
- Part B (Regression): House Price prediction
    * Linear Regression & Decision Tree Regressor
    * Train/test split (80/20)
    * Metrics: MSE, RMSE, MAE, R²
    * Saved via joblib for Project 05 Streamlit app
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
P01_CLEANED = BASE_DIR.parent / "project_01_titanic_eda" / "outputs" / "titanic_cleaned.csv"
P05_MODELS_DIR = BASE_DIR.parent / "project_05_streamlit_ml_app" / "models"


def load_titanic_for_ml() -> pd.DataFrame:
    if P01_CLEANED.exists():
        df = pd.read_csv(P01_CLEANED)
    else:
        df = sns.load_dataset("titanic").drop_duplicates().reset_index(drop=True)
        df["age"] = df["age"].fillna(df.groupby(["pclass", "sex"])["age"].transform("median"))
        df["age"] = df["age"].fillna(df["age"].median())
        df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])

    df["family_size"] = df["sibsp"] + df["parch"] + 1
    df["is_alone"] = (df["family_size"] == 1).astype(int)
    return df


def generate_house_price_data(n_samples: int = 1200, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic housing dataset for Linear Regression & Decision Tree Regression."""
    rng = np.random.default_rng(seed)
    sqft = rng.normal(1950, 620, n_samples).clip(650, 4800).round(0)
    bedrooms = rng.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.07, 0.22, 0.36, 0.25, 0.10])
    bathrooms = np.clip(np.round(bedrooms * 0.7 + rng.normal(0.3, 0.4, n_samples)), 1, 5)
    house_age = rng.integers(0, 75, size=n_samples)
    distance_km = rng.gamma(2.5, 4.0, size=n_samples).clip(0.5, 38.0).round(1)
    neighborhood_score = rng.integers(1, 11, size=n_samples)  # 1 (low) to 10 (prime)

    noise = rng.normal(0, 26000, size=n_samples)
    price = (
        65000
        + 165 * sqft
        + 14000 * bedrooms
        + 18500 * bathrooms
        - 1350 * house_age
        - 4200 * distance_km
        + 21500 * neighborhood_score
        + noise
    )
    price = np.clip(price, 95000, 1450000).round(-2)

    return pd.DataFrame(
        {
            "sqft": sqft,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "house_age": house_age,
            "distance_km": distance_km,
            "neighborhood_score": neighborhood_score,
            "price": price,
        }
    )


def train_classification_models() -> dict:
    print("\n" + "=" * 70)
    print("PART A: CLASSIFICATION — TITANIC SURVIVAL PREDICTION")
    print("=" * 70)

    df = load_titanic_for_ml()
    feature_cols = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked", "family_size", "is_alone"]
    X = df[feature_cols]
    y = df["survived"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    numeric_features = ["pclass", "age", "sibsp", "parch", "fare", "family_size", "is_alone"]
    categorical_features = ["sex", "embarked"]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )

    candidates = {
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=5, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=500, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=7, min_samples_leaf=3, random_state=42),
    }

    results = {}
    best_name = None
    best_f1 = -1.0
    best_pipe = None
    best_preds = None

    for name, model in candidates.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)

        results[name] = {
            "accuracy": round(float(acc), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "roc_auc": round(float(auc), 4),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        }
        print(f"  {name:<22} | Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            best_name = name
            best_pipe = pipe
            best_preds = y_pred

    print(f"\n[BEST CLASSIFIER] {best_name} (F1={best_f1:.4f})")
    print("\nClassification Report (Best Model):")
    print(classification_report(y_test, best_preds, target_names=["Did Not Survive", "Survived"]))

    # Save Confusion Matrix PNG
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    cm = confusion_matrix(y_test, best_preds)
    ConfusionMatrixDisplay(cm, display_labels=["Did Not Survive", "Survived"]).plot(
        ax=axes[0], cmap="Blues", colorbar=False
    )
    axes[0].set_title(f"Confusion Matrix — {best_name}")

    # Model comparison bar chart
    comp_df = pd.DataFrame(results).T[["accuracy", "f1", "roc_auc"]].reset_index().rename(columns={"index": "Model"})
    comp_melt = comp_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
    sns.barplot(data=comp_melt, x="Model", y="Score", hue="Metric", palette=["#1E3A8A", "#0D9488", "#F59E0B"], ax=axes[1])
    axes[1].set_ylim(0.5, 1.0)
    axes[1].set_title("Classifier Performance Comparison")
    axes[1].set_ylabel("Score")
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    sns.despine(ax=axes[1])
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "01_classification_confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Save model artifact
    model_path = OUTPUT_DIR / "survival_classifier.joblib"
    joblib.dump(best_pipe, model_path)

    return {
        "best_model": best_name,
        "feature_cols": feature_cols,
        "models": results,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "model_file": model_path.name,
    }


def train_regression_models() -> dict:
    print("\n" + "=" * 70)
    print("PART B: REGRESSION — HOUSE PRICE PREDICTION")
    print("=" * 70)

    df = generate_house_price_data(n_samples=1200, seed=42)
    df.to_csv(OUTPUT_DIR / "house_prices_dataset.csv", index=False)

    feature_cols = ["sqft", "bedrooms", "bathrooms", "house_age", "distance_km", "neighborhood_score"]
    X = df[feature_cols]
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

    candidates = {
        "Linear Regression": Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
        "Decision Tree Regressor": DecisionTreeRegressor(max_depth=7, min_samples_leaf=8, random_state=42),
    }

    results = {}
    best_name = None
    best_rmse = float("inf")
    best_pipe = None
    best_preds = None

    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        results[name] = {
            "mse": round(float(mse), 2),
            "rmse": round(float(rmse), 2),
            "mae": round(float(mae), 2),
            "r2": round(float(r2), 4),
        }
        print(f"  {name:<25} | MSE: {mse:,.0f} | RMSE: ${rmse:,.0f} | MAE: ${mae:,.0f} | R²: {r2:.4f}")

        if rmse < best_rmse:
            best_rmse = rmse
            best_name = name
            best_pipe = pipe
            best_preds = y_pred

    print(f"\n[BEST REGRESSOR] {best_name} (RMSE=${best_rmse:,.0f})")

    # Actual vs Predicted & Residuals plots
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    axes[0].scatter(y_test / 1000, best_preds / 1000, alpha=0.55, color="#1E3A8A", edgecolor="white", linewidth=0.4)
    min_val = min(y_test.min(), best_preds.min()) / 1000
    max_val = max(y_test.max(), best_preds.max()) / 1000
    axes[0].plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Ideal Fit")
    axes[0].set_title(f"Actual vs. Predicted House Prices ({best_name})")
    axes[0].set_xlabel("Actual Price ($K)")
    axes[0].set_ylabel("Predicted Price ($K)")
    axes[0].legend()

    residuals = (y_test - best_preds) / 1000
    sns.histplot(residuals, kde=True, color="#0D9488", bins=25, ax=axes[1])
    axes[1].axvline(0, color="#DC2626", linestyle="--", linewidth=1.8)
    axes[1].set_title("Residuals Distribution (Actual − Predicted)")
    axes[1].set_xlabel("Error ($K)")
    axes[1].set_ylabel("Count")
    sns.despine(fig=fig)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "02_house_price_regression.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    model_path = OUTPUT_DIR / "house_price_regressor.joblib"
    joblib.dump(best_pipe, model_path)

    return {
        "best_model": best_name,
        "feature_cols": feature_cols,
        "models": results,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "model_file": model_path.name,
    }


def main() -> None:
    cls_metrics = train_classification_models()
    reg_metrics = train_regression_models()

    metrics = {"classification": cls_metrics, "regression": reg_metrics}
    metrics_path = OUTPUT_DIR / "evaluation_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Copy artifacts into Project 05 models/ folder so Streamlit works standalone
    P05_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for fname in [
        "survival_classifier.joblib",
        "house_price_regressor.joblib",
        "evaluation_metrics.json",
        "01_classification_confusion_matrix.png",
        "02_house_price_regression.png",
    ]:
        src = OUTPUT_DIR / fname
        if src.exists():
            shutil.copy2(src, P05_MODELS_DIR / fname)

    # Save Markdown ML Report
    cls_rows = "\n".join(
        f"| {m} | {v['accuracy']:.4f} | {v['precision']:.4f} | {v['recall']:.4f} | {v['f1']:.4f} | {v['roc_auc']:.4f} |"
        for m, v in cls_metrics["models"].items()
    )
    reg_rows = "\n".join(
        f"| {m} | {v['mse']:,.2f} | ${v['rmse']:,.2f} | ${v['mae']:,.2f} | {v['r2']:.4f} |"
        for m, v in reg_metrics["models"].items()
    )
    report = f"""# Project 04: Supervised Machine Learning Report

## Part A — Classification (Titanic Survival Prediction)
- **Train / Test Split:** {cls_metrics['train_size']} / {cls_metrics['test_size']} (80/20 stratified)
- **Best Model:** **{cls_metrics['best_model']}** (saved as `survival_classifier.joblib`)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
{cls_rows}

## Part B — Regression (House Price Prediction)
- **Train / Test Split:** {reg_metrics['train_size']} / {reg_metrics['test_size']} (80/20)
- **Best Model:** **{reg_metrics['best_model']}** (saved as `house_price_regressor.joblib`)

| Model | MSE | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
{reg_rows}
"""
    (OUTPUT_DIR / "ml_report.md").write_text(report, encoding="utf-8")

    print(f"\n[DONE] Models & metrics saved to: {OUTPUT_DIR}")
    print(f"[DONE] Synced model artifacts to Project 05: {P05_MODELS_DIR}")


if __name__ == "__main__":
    main()
