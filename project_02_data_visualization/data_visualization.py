"""
Project 02: Data Visualization with Matplotlib & Seaborn
--------------------------------------------------------
Creates publication-quality visual data graphics with custom color palettes
and polished formatting:
1. Bar charts (Survival rate by Class & Gender)
2. Scatter plot (Age vs Fare colored by Survival)
3. Histograms with KDE (Age & Fare distributions)
4. Box plots (Age & Fare spread and outliers)
5. Correlation matrix heatmap (annotated, upper triangle masked)
6. Multi-panel storytelling dashboard
"""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
P01_CLEANED = BASE_DIR.parent / "project_01_titanic_eda" / "outputs" / "titanic_cleaned.csv"

# Custom cohesive brand color palette
PALETTE = {
    "primary": "#1E3A8A",     # Deep navy
    "secondary": "#0D9488",   # Teal
    "accent": "#F59E0B",      # Amber
    "danger": "#DC2626",      # Crimson
    "muted": "#64748B",       # Slate gray
    "bg": "#F8FAFC",          # Soft off-white
}
SURVIVAL_PALETTE = {0: "#E11D48", 1: "#0D9488"}
CLASS_PALETTE = ["#1E3A8A", "#2563EB", "#60A5FA"]


def configure_theme() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": PALETTE["bg"],
            "axes.edgecolor": "#CBD5E1",
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
        }
    )


def load_data() -> pd.DataFrame:
    if P01_CLEANED.exists():
        print(f"[INFO] Loading cleaned Titanic data from {P01_CLEANED}")
        return pd.read_csv(P01_CLEANED)

    print("[INFO] Loading Titanic dataset directly from Seaborn...")
    df = sns.load_dataset("titanic").drop_duplicates().reset_index(drop=True)
    df["age"] = df["age"].fillna(df.groupby(["pclass", "sex"])["age"].transform("median"))
    df["age"] = df["age"].fillna(df["age"].median())
    df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])
    df["family_size"] = df["sibsp"] + df["parch"] + 1
    return df


def plot_bar_charts(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    # Left: Survival rate by Class & Sex
    ax = axes[0]
    sns.barplot(
        data=df,
        x="pclass",
        y="survived",
        hue="sex",
        palette={"male": PALETTE["primary"], "female": PALETTE["secondary"]},
        errorbar=None,
        ax=ax,
    )
    ax.set_title("Survival Rate by Class & Gender")
    ax.set_xlabel("Passenger Class")
    ax.set_ylabel("Survival Rate")
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y*100:.0f}%"))
    ax.set_xticklabels(["1st Class", "2nd Class", "3rd Class"])
    for container in ax.containers:
        ax.bar_label(container, labels=[f"{v*100:.1f}%" for v in container.datavalues], padding=4, fontsize=9)
    ax.legend(title="Gender", frameon=True, facecolor="white")

    # Right: Passenger count by Embarkation Town & Survival
    ax = axes[1]
    emb_col = "embark_town" if "embark_town" in df.columns else "embarked"
    sns.countplot(
        data=df,
        x=emb_col,
        hue="survived",
        palette=SURVIVAL_PALETTE,
        ax=ax,
    )
    ax.set_title("Passenger Counts by Embarkation Port")
    ax.set_xlabel("Embarkation Port")
    ax.set_ylabel("Number of Passengers")
    for container in ax.containers:
        ax.bar_label(container, padding=3, fontsize=9)
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles, ["Did Not Survive", "Survived"], title="Outcome", frameon=True, facecolor="white")

    fig.suptitle("Titanic Survival — Categorical Comparisons", fontsize=15, fontweight="bold", y=1.02)
    sns.despine(fig=fig)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "01_bar_chart_survival.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_scatter(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 6))
    sns.scatterplot(
        data=df,
        x="age",
        y="fare",
        hue="survived",
        style="pclass",
        palette=SURVIVAL_PALETTE,
        alpha=0.78,
        s=65,
        edgecolor="white",
        linewidth=0.5,
        ax=ax,
    )
    ax.set_yscale("symlog", linthresh=10)
    ax.set_title("Age vs. Fare Paid (Log Scale) Colored by Survival Outcome", pad=12)
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Ticket Fare (GBP, symlog scale)")

    handles, labels = ax.get_legend_handles_labels()
    new_labels = []
    for lbl in labels:
        if lbl == "0":
            new_labels.append("Did Not Survive")
        elif lbl == "1":
            new_labels.append("Survived")
        elif lbl == "survived":
            new_labels.append("Outcome")
        elif lbl == "pclass":
            new_labels.append("Class")
        else:
            new_labels.append(lbl)
    ax.legend(handles, new_labels, bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True, facecolor="white")

    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "02_scatter_age_fare.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_histograms(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # Age distribution
    sns.histplot(
        data=df,
        x="age",
        hue="survived",
        kde=True,
        bins=25,
        palette=SURVIVAL_PALETTE,
        alpha=0.45,
        ax=axes[0],
    )
    axes[0].set_title("Age Distribution by Survival")
    axes[0].set_xlabel("Age (years)")
    axes[0].set_ylabel("Count")
    axes[0].legend(["Survived", "Did Not Survive"], title="Outcome", frameon=True, facecolor="white")

    # Fare distribution (capped at 99th percentile for readability)
    fare_cap = df["fare"].quantile(0.98)
    sns.histplot(
        data=df[df["fare"] <= fare_cap],
        x="fare",
        hue="survived",
        kde=True,
        bins=28,
        palette=SURVIVAL_PALETTE,
        alpha=0.45,
        ax=axes[1],
    )
    axes[1].set_title("Fare Distribution by Survival (up to 98th pct)")
    axes[1].set_xlabel("Ticket Fare (GBP)")
    axes[1].set_ylabel("Count")
    axes[1].legend(["Survived", "Did Not Survive"], title="Outcome", frameon=True, facecolor="white")

    fig.suptitle("Numeric Distributions with Kernel Density Estimates", fontsize=15, fontweight="bold", y=1.02)
    sns.despine(fig=fig)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "03_histograms_distributions.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_boxplots(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    sns.boxplot(
        data=df,
        x="pclass",
        y="age",
        hue="survived",
        palette=SURVIVAL_PALETTE,
        fliersize=4,
        ax=axes[0],
    )
    axes[0].set_title("Age Spread by Class & Survival")
    axes[0].set_xlabel("Passenger Class")
    axes[0].set_ylabel("Age (years)")
    axes[0].set_xticklabels(["1st Class", "2nd Class", "3rd Class"])
    handles, _ = axes[0].get_legend_handles_labels()
    axes[0].legend(handles, ["Did Not Survive", "Survived"], title="Outcome", frameon=True, facecolor="white")

    fare_cap = df["fare"].quantile(0.97)
    sns.boxplot(
        data=df[df["fare"] <= fare_cap],
        x="pclass",
        y="fare",
        palette=CLASS_PALETTE,
        hue="pclass",
        legend=False,
        fliersize=4,
        ax=axes[1],
    )
    axes[1].set_title("Ticket Fare Distribution by Class (<= 97th pct)")
    axes[1].set_xlabel("Passenger Class")
    axes[1].set_ylabel("Fare (GBP)")
    axes[1].set_xticklabels(["1st Class", "2nd Class", "3rd Class"])

    fig.suptitle("Box Plots — Quartiles & Outlier Analysis", fontsize=15, fontweight="bold", y=1.02)
    sns.despine(fig=fig)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "04_boxplots_outliers.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    numeric_df = df.copy()
    numeric_df["sex_num"] = (numeric_df["sex"] == "female").astype(int)
    if "alone" in numeric_df.columns:
        numeric_df["alone_num"] = numeric_df["alone"].astype(int)
    cols = [c for c in ["survived", "pclass", "sex_num", "age", "sibsp", "parch", "family_size", "fare", "alone_num"] if c in numeric_df.columns]
    corr = numeric_df[cols].corr()

    mask = np.triu(np.ones_like(corr, dtype=bool))
    cmap = sns.diverging_palette(230, 15, as_cmap=True)

    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(
        corr,
        mask=mask,
        cmap=cmap,
        vmin=-1,
        vmax=1,
        center=0,
        annot=True,
        fmt=".2f",
        square=True,
        linewidths=1.0,
        linecolor="white",
        cbar_kws={"shrink": 0.8, "label": "Pearson Correlation (r)"},
        ax=ax,
    )
    ax.set_title("Correlation Matrix Heatmap — Titanic Features", fontsize=14, pad=14)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "05_correlation_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_storytelling_dashboard(df: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(15, 9.5))
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.25)

    # Panel 1: Survival rate by Sex & Class
    ax1 = fig.add_subplot(gs[0, 0])
    sns.barplot(
        data=df,
        x="pclass",
        y="survived",
        hue="sex",
        palette={"male": PALETTE["primary"], "female": PALETTE["secondary"]},
        errorbar=None,
        ax=ax1,
    )
    ax1.set_title("1. Survival Rate by Class & Gender")
    ax1.set_xlabel("Class")
    ax1.set_ylabel("Survival Rate")
    ax1.set_ylim(0, 1.12)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y*100:.0f}%"))
    ax1.set_xticklabels(["1st", "2nd", "3rd"])
    for container in ax1.containers:
        ax1.bar_label(container, labels=[f"{v*100:.0f}%" for v in container.datavalues], padding=2, fontsize=8.5)

    # Panel 2: Age KDE by Survival
    ax2 = fig.add_subplot(gs[0, 1])
    sns.kdeplot(data=df, x="age", hue="survived", fill=True, palette=SURVIVAL_PALETTE, alpha=0.35, ax=ax2)
    ax2.set_title("2. Age Density by Survival Outcome")
    ax2.set_xlabel("Age (years)")
    ax2.set_ylabel("Density")
    ax2.legend(["Survived", "Did Not Survive"], title="Outcome")

    # Panel 3: Survival Rate by Family Size
    ax3 = fig.add_subplot(gs[1, 0])
    fam = df.groupby("family_size", observed=False)["survived"].mean().reset_index()
    fam = fam[fam["family_size"] <= 7]
    sns.barplot(data=fam, x="family_size", y="survived", color=PALETTE["accent"], ax=ax3)
    ax3.set_title("3. Survival Rate by Family Size")
    ax3.set_xlabel("Family Size (incl. passenger)")
    ax3.set_ylabel("Survival Rate")
    ax3.set_ylim(0, 0.9)
    ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y*100:.0f}%"))
    for container in ax3.containers:
        ax3.bar_label(container, labels=[f"{v*100:.0f}%" for v in container.datavalues], padding=3, fontsize=8.5)

    # Panel 4: Mini correlation heatmap
    ax4 = fig.add_subplot(gs[1, 1])
    num = df.copy()
    num["sex_num"] = (num["sex"] == "female").astype(int)
    corr_cols = [c for c in ["survived", "pclass", "sex_num", "age", "fare", "family_size"] if c in num.columns]
    sns.heatmap(
        num[corr_cols].corr(),
        annot=True,
        fmt=".2f",
        cmap=sns.diverging_palette(230, 15, as_cmap=True),
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.8,
        ax=ax4,
    )
    ax4.set_title("4. Key Feature Correlations")

    fig.suptitle(
        "Titanic Survival Story — Who Had the Highest Chance of Survival?",
        fontsize=17,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(OUTPUT_DIR / "06_storytelling_dashboard.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    configure_theme()
    df = load_data()
    print("[INFO] Generating visualizations...")
    plot_bar_charts(df)
    plot_scatter(df)
    plot_histograms(df)
    plot_boxplots(df)
    plot_correlation_heatmap(df)
    plot_storytelling_dashboard(df)
    print(f"[DONE] All 6 high-resolution charts saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
