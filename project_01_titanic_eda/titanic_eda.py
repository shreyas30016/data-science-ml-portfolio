"""
Project 01: Exploratory Data Analysis (EDA) on Titanic Dataset
------------------------------------------------------------
Demonstrates:
1. DataFrame inspection (head, tail, shape, info, describe, dtypes)
2. Handling missing values and duplicate records
3. Grouping and aggregation analysis for statistical insights
4. Exporting cleaned data and a structured Markdown EDA report
"""

from __future__ import annotations

import io
from pathlib import Path
import numpy as np
import pandas as pd

try:
    import seaborn as sns
except ImportError:
    sns = None


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_titanic_dataset() -> pd.DataFrame:
    """Load Titanic dataset via Seaborn, with fallback to synthetic classic-schema data."""
    if sns is not None:
        try:
            df = sns.load_dataset("titanic")
            print("[INFO] Loaded Titanic dataset from Seaborn.")
            return df
        except Exception as exc:
            print(f"[WARN] Could not fetch online Titanic dataset ({exc}). Using local fallback generator.")

    rng = np.random.default_rng(42)
    n = 891
    pclass = rng.choice([1, 2, 3], size=n, p=[0.24, 0.21, 0.55])
    sex = rng.choice(["male", "female"], size=n, p=[0.65, 0.35])
    age = np.clip(rng.normal(29.7, 14.5, size=n), 0.5, 80.0).round(1)
    sibsp = rng.choice([0, 1, 2, 3, 4], size=n, p=[0.68, 0.23, 0.05, 0.03, 0.01])
    parch = rng.choice([0, 1, 2, 3], size=n, p=[0.76, 0.13, 0.09, 0.02])
    fare_base = np.where(pclass == 1, 84.0, np.where(pclass == 2, 20.5, 13.7))
    fare = np.clip(rng.gamma(2.0, fare_base / 2.0), 0.0, 512.0).round(2)
    embarked = rng.choice(["S", "C", "Q"], size=n, p=[0.72, 0.19, 0.09])

    surv_prob = (
        0.15
        + 0.45 * (sex == "female")
        + 0.22 * (pclass == 1)
        + 0.10 * (pclass == 2)
        + 0.12 * (age < 12)
    )
    surv_prob = np.clip(surv_prob, 0.05, 0.95)
    survived = (rng.random(n) < surv_prob).astype(int)

    df = pd.DataFrame(
        {
            "survived": survived,
            "pclass": pclass,
            "sex": sex,
            "age": age,
            "sibsp": sibsp,
            "parch": parch,
            "fare": fare,
            "embarked": embarked,
            "class": pd.Categorical(
                np.where(pclass == 1, "First", np.where(pclass == 2, "Second", "Third")),
                categories=["First", "Second", "Third"],
                ordered=True,
            ),
            "who": np.where(age < 16, "child", np.where(sex == "male", "man", "woman")),
            "adult_male": (sex == "male") & (age >= 16),
            "deck": rng.choice(["A", "B", "C", "D", "E", np.nan], size=n, p=[0.02, 0.05, 0.07, 0.04, 0.04, 0.78]),
            "embark_town": pd.Series(embarked).map({"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}),
            "alive": np.where(survived == 1, "yes", "no"),
            "alone": (sibsp + parch) == 0,
        }
    )
    # Introduce realistic missing values
    df.loc[rng.choice(n, size=177, replace=False), "age"] = np.nan
    df.loc[rng.choice(n, size=2, replace=False), ["embarked", "embark_town"]] = np.nan
    return df


def run_eda() -> None:
    df_raw = load_titanic_dataset()

    # 1. DataFrame Operations (head, info, describe)
    print("\n" + "=" * 70)
    print("1. INITIAL DATAFRAME INSPECTION")
    print("=" * 70)
    print(f"Shape: {df_raw.shape[0]} rows x {df_raw.shape[1]} columns")
    print("\n--- head(5) ---")
    print(df_raw.head(5))

    print("\n--- info() ---")
    info_buf = io.StringIO()
    df_raw.info(buf=info_buf)
    info_text = info_buf.getvalue()
    print(info_text)

    print("--- describe() (numeric) ---")
    desc_num = df_raw.describe().round(2)
    print(desc_num)

    print("\n--- describe(include='object') ---")
    obj_cols = df_raw.select_dtypes(include=["object", "category", "string"]).columns
    if len(obj_cols) > 0:
        print(df_raw[obj_cols].describe())

    # 2. Handling Missing Values & Duplicates
    print("\n" + "=" * 70)
    print("2. MISSING VALUES & DUPLICATES HANDLING")
    print("=" * 70)
    missing_before = pd.DataFrame(
        {
            "missing_count": df_raw.isna().sum(),
            "missing_pct": (df_raw.isna().mean() * 100).round(2),
        }
    )
    missing_before = missing_before[missing_before["missing_count"] > 0].sort_values(
        "missing_count", ascending=False
    )
    print("\nMissing values BEFORE cleaning:")
    print(missing_before if not missing_before.empty else "None")

    dup_count_before = int(df_raw.duplicated().sum())
    print(f"\nDuplicate rows BEFORE cleaning: {dup_count_before}")

    df_clean = df_raw.copy()

    # Drop duplicate rows
    df_clean = df_clean.drop_duplicates().reset_index(drop=True)

    # Drop 'deck' if > 60% missing
    if "deck" in df_clean.columns and df_clean["deck"].isna().mean() > 0.60:
        df_clean = df_clean.drop(columns=["deck"])

    # Impute 'age' with group median by pclass & sex
    if "age" in df_clean.columns:
        df_clean["age"] = df_clean["age"].fillna(
            df_clean.groupby(["pclass", "sex"])["age"].transform("median")
        )
        df_clean["age"] = df_clean["age"].fillna(df_clean["age"].median())

    # Impute 'embarked' and 'embark_town' with mode
    for col in ["embarked", "embark_town"]:
        if col in df_clean.columns and df_clean[col].isna().any():
            mode_val = df_clean[col].mode(dropna=True)[0]
            df_clean[col] = df_clean[col].fillna(mode_val)

    # Impute any remaining numeric columns with median
    for col in df_clean.select_dtypes(include=[np.number]).columns:
        if df_clean[col].isna().any():
            df_clean[col] = df_clean[col].fillna(df_clean[col].median())

    # Feature enrichment for EDA grouping
    df_clean["family_size"] = df_clean["sibsp"] + df_clean["parch"] + 1
    df_clean["age_group"] = pd.cut(
        df_clean["age"],
        bins=[0, 12, 18, 35, 55, 100],
        labels=["Child (0-12)", "Teen (13-18)", "Young Adult (19-35)", "Adult (36-55)", "Senior (56+)"],
    )
    df_clean["fare_quartile"] = pd.qcut(
        df_clean["fare"].rank(method="first"),
        q=4,
        labels=["Q1 (Lowest)", "Q2 (Low-Mid)", "Q3 (Mid-High)", "Q4 (Highest)"],
    )

    missing_after_total = int(df_clean.isna().sum().sum())
    dup_count_after = int(df_clean.duplicated().sum())
    print(f"Rows AFTER removing duplicates: {len(df_clean)} (removed {len(df_raw) - len(df_clean)})")
    print(f"Missing values AFTER cleaning: {missing_after_total}")
    print(f"Duplicate rows AFTER cleaning: {dup_count_after}")

    # 3. Grouping and Aggregation Analysis
    print("\n" + "=" * 70)
    print("3. GROUPING & AGGREGATION INSIGHTS")
    print("=" * 70)

    overall_survival = df_clean["survived"].mean() * 100
    print(f"\nOverall Survival Rate: {overall_survival:.2f}%")

    by_sex = df_clean.groupby("sex", observed=False).agg(
        passengers=("survived", "count"),
        survivors=("survived", "sum"),
        survival_rate=("survived", lambda s: round(s.mean() * 100, 2)),
        avg_age=("age", "mean"),
        avg_fare=("fare", "mean"),
    ).round(2)
    print("\nSurvival by Sex:")
    print(by_sex)

    by_class = df_clean.groupby("pclass", observed=False).agg(
        passengers=("survived", "count"),
        survivors=("survived", "sum"),
        survival_rate=("survived", lambda s: round(s.mean() * 100, 2)),
        avg_age=("age", "mean"),
        median_fare=("fare", "median"),
    ).round(2)
    print("\nSurvival by Passenger Class (pclass):")
    print(by_class)

    by_class_sex = (
        df_clean.groupby(["pclass", "sex"], observed=False)["survived"]
        .agg(count="count", survival_rate=lambda s: round(s.mean() * 100, 2))
    )
    print("\nSurvival by Class x Sex:")
    print(by_class_sex)

    by_age_group = df_clean.groupby("age_group", observed=False).agg(
        passengers=("survived", "count"),
        survival_rate=("survived", lambda s: round(s.mean() * 100, 2)),
        avg_fare=("fare", "mean"),
    ).round(2)
    print("\nSurvival by Age Group:")
    print(by_age_group)

    by_embarked = df_clean.groupby("embark_town", observed=False).agg(
        passengers=("survived", "count"),
        survival_rate=("survived", lambda s: round(s.mean() * 100, 2)),
        avg_fare=("fare", "mean"),
    ).round(2)
    print("\nSurvival by Embarkation Town:")
    print(by_embarked)

    by_fare_q = df_clean.groupby("fare_quartile", observed=False).agg(
        passengers=("survived", "count"),
        survival_rate=("survived", lambda s: round(s.mean() * 100, 2)),
        min_fare=("fare", "min"),
        max_fare=("fare", "max"),
    ).round(2)
    print("\nSurvival by Fare Quartile:")
    print(by_fare_q)

    # Save cleaned dataset
    cleaned_csv = OUTPUT_DIR / "titanic_cleaned.csv"
    df_clean.to_csv(cleaned_csv, index=False)

    # Save Markdown EDA Report
    report_path = OUTPUT_DIR / "eda_report.md"
    report = f"""# Project 01: Titanic Exploratory Data Analysis Report

## 1. Dataset Overview
- **Raw shape:** {df_raw.shape[0]} rows × {df_raw.shape[1]} columns
- **Cleaned shape:** {df_clean.shape[0]} rows × {df_clean.shape[1]} columns
- **Duplicates removed:** {dup_count_before}
- **Missing values remaining:** {missing_after_total}
- **Overall survival rate:** **{overall_survival:.2f}%**

## 2. Numeric Summary Statistics (`describe()`)
{desc_num.to_markdown()}

## 3. Missing Values Handled (Before Cleaning)
{missing_before.to_markdown() if not missing_before.empty else "No missing values detected."}

Cleaning strategy:
- Dropped `deck` column (high missingness > 60%).
- Imputed `age` using median grouped by `(pclass, sex)`.
- Imputed `embarked` and `embark_town` using the mode.
- Removed exact duplicate rows.

## 4. Grouping & Aggregation Insights

### Survival by Sex
{by_sex.to_markdown()}

### Survival by Passenger Class
{by_class.to_markdown()}

### Survival by Age Group
{by_age_group.to_markdown()}

### Survival by Embarkation Town
{by_embarked.to_markdown()}

### Survival by Fare Quartile
{by_fare_q.to_markdown()}

## 5. Key Statistical Takeaways
1. **Gender was the strongest survival factor:** Female passengers survived at a dramatically higher rate ({by_sex.loc['female', 'survival_rate']:.2f}%) than male passengers ({by_sex.loc['male', 'survival_rate']:.2f}%).
2. **Socio-economic class mattered strongly:** 1st class passengers had the highest survival rate ({by_class.loc[1, 'survival_rate']:.2f}%), followed by 2nd class ({by_class.loc[2, 'survival_rate']:.2f}%), then 3rd class ({by_class.loc[3, 'survival_rate']:.2f}%).
3. **Fare correlates with survival:** Passengers in the highest fare quartile (Q4) had a survival rate of {by_fare_q.loc['Q4 (Highest)', 'survival_rate']:.2f}% vs. {by_fare_q.loc['Q1 (Lowest)', 'survival_rate']:.2f}% in Q1.
4. **Children fared better than adults:** Children (0–12) achieved a survival rate of {by_age_group.loc['Child (0-12)', 'survival_rate']:.2f}%.
"""
    report_path.write_text(report, encoding="utf-8")

    print(f"\n[DONE] Saved cleaned dataset to: {cleaned_csv}")
    print(f"[DONE] Saved EDA report to:      {report_path}")


if __name__ == "__main__":
    run_eda()
