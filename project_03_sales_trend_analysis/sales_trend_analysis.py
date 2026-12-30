"""
Project 03: Customer Churn & E-Commerce Sales Trend Analysis
------------------------------------------------------------
End-to-end business intelligence analysis featuring:
1. Realistic e-commerce transaction dataset generation (3,000 orders, 2024–2025)
2. Feature engineering & date extraction (year, month, quarter, day_of_week, revenue, profit, RFM)
3. Pivot tables and MoM / rolling trend calculations
4. Customer segmentation & churn risk analysis
5. Visualizations and actionable business recommendations report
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


def generate_ecommerce_data(n_orders: int = 3000, seed: int = 42) -> pd.DataFrame:
    """Create a realistic e-commerce sales dataset spanning Jan 2024 – Dec 2025."""
    rng = np.random.default_rng(seed)

    n_customers = 650
    customer_ids = [f"CUST-{i:04d}" for i in range(1, n_customers + 1)]
    segments = rng.choice(
        ["Consumer", "SMB", "Enterprise"],
        size=n_customers,
        p=[0.55, 0.30, 0.15],
    )
    regions = rng.choice(
        ["North", "South", "East", "West"],
        size=n_customers,
        p=[0.28, 0.24, 0.22, 0.26],
    )
    cust_meta = pd.DataFrame(
        {"customer_id": customer_ids, "customer_segment": segments, "region": regions}
    )

    # Assign order probability (Enterprise & loyal customers order more often)
    seg_weights = np.where(segments == "Enterprise", 2.2, np.where(segments == "SMB", 1.5, 1.0))
    # Simulate some customers churning (stop ordering before late 2025)
    churn_prone = rng.random(n_customers) < 0.22
    seg_weights = np.where(churn_prone, seg_weights * 0.45, seg_weights)
    cust_probs = seg_weights / seg_weights.sum()

    chosen_idx = rng.choice(n_customers, size=n_orders, p=cust_probs)
    orders = cust_meta.iloc[chosen_idx].reset_index(drop=True)

    # Order dates with Q4 holiday seasonality and upward growth trend
    date_range = pd.date_range("2024-01-01", "2025-12-31", freq="D")
    month_season = np.array([0.85, 0.80, 0.92, 0.95, 1.00, 1.05, 0.98, 1.02, 1.10, 1.20, 1.45, 1.60])
    day_weights = np.array(
        [month_season[d.month - 1] * (1.0 + 0.18 * (d.year - 2024)) for d in date_range]
    )
    day_weights /= day_weights.sum()
    order_dates = rng.choice(date_range, size=n_orders, p=day_weights)
    orders["order_date"] = pd.to_datetime(order_dates)

    # Pull churn-prone customers' dates earlier so churn shows realistically
    churn_cust_set = set(np.array(customer_ids)[churn_prone])
    is_churn_cust = orders["customer_id"].isin(churn_cust_set)
    cutoff_shift = rng.integers(120, 260, size=n_orders)
    orders.loc[is_churn_cust & (orders["order_date"] > "2025-06-15"), "order_date"] = (
        orders.loc[is_churn_cust & (orders["order_date"] > "2025-06-15"), "order_date"]
        - pd.to_timedelta(cutoff_shift[is_churn_cust & (orders["order_date"] > "2025-06-15")], unit="D")
    )
    orders["order_date"] = orders["order_date"].clip(lower=pd.Timestamp("2024-01-01"))

    categories = ["Electronics", "Home & Office", "Apparel", "Accessories", "Software"]
    cat_prices = {
        "Electronics": (280.0, 120.0, 0.24),
        "Home & Office": (140.0, 55.0, 0.34),
        "Apparel": (68.0, 25.0, 0.42),
        "Accessories": (42.0, 16.0, 0.48),
        "Software": (190.0, 60.0, 0.72),
    }
    cat_probs = [0.24, 0.20, 0.22, 0.20, 0.14]
    orders["category"] = rng.choice(categories, size=n_orders, p=cat_probs)

    unit_price = np.zeros(n_orders)
    margin_base = np.zeros(n_orders)
    for cat, (mu, sigma, margin) in cat_prices.items():
        mask = orders["category"] == cat
        unit_price[mask] = np.clip(rng.normal(mu, sigma, size=mask.sum()), 15.0, 1200.0)
        margin_base[mask] = margin

    orders["order_id"] = [f"ORD-{10000 + i}" for i in range(n_orders)]
    orders["unit_price"] = unit_price.round(2)
    orders["quantity"] = np.where(
        orders["customer_segment"] == "Enterprise",
        rng.integers(2, 10, size=n_orders),
        np.where(orders["customer_segment"] == "SMB", rng.integers(1, 6, size=n_orders), rng.integers(1, 4, size=n_orders)),
    )
    orders["discount_pct"] = rng.choice([0.0, 0.05, 0.10, 0.15, 0.20, 0.25], size=n_orders, p=[0.42, 0.18, 0.16, 0.12, 0.08, 0.04])
    orders["payment_method"] = rng.choice(["Credit Card", "UPI / Digital Wallet", "Bank Transfer", "Net Banking"], size=n_orders, p=[0.46, 0.30, 0.14, 0.10])
    orders["base_margin"] = margin_base

    orders = orders[
        [
            "order_id",
            "order_date",
            "customer_id",
            "customer_segment",
            "region",
            "category",
            "unit_price",
            "quantity",
            "discount_pct",
            "payment_method",
            "base_margin",
        ]
    ].sort_values("order_date").reset_index(drop=True)

    return orders


def engineer_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Perform date extraction, financial metrics, and RFM churn segmentation."""
    df = df.copy()
    df["order_date"] = pd.to_datetime(df["order_date"])

    # Date extraction
    df["year"] = df["order_date"].dt.year
    df["month"] = df["order_date"].dt.month
    df["year_month"] = df["order_date"].dt.to_period("M").astype(str)
    df["quarter"] = df["year"].astype(str) + "-Q" + df["order_date"].dt.quarter.astype(str)
    df["day_of_week"] = df["order_date"].dt.day_name()
    df["is_weekend"] = df["order_date"].dt.dayofweek >= 5

    # Financial features
    df["gross_sales"] = (df["unit_price"] * df["quantity"]).round(2)
    df["discount_amount"] = (df["gross_sales"] * df["discount_pct"]).round(2)
    df["revenue"] = (df["gross_sales"] - df["discount_amount"]).round(2)
    cost = df["gross_sales"] * (1.0 - df["base_margin"])
    df["profit"] = (df["revenue"] - cost).round(2)
    df["profit_margin_pct"] = np.where(df["revenue"] > 0, (df["profit"] / df["revenue"]) * 100, 0.0).round(2)

    # Customer-level RFM & Churn Flag (snapshot = 1 day after max order date)
    snapshot_date = df["order_date"].max() + pd.Timedelta(days=1)
    rfm = df.groupby(["customer_id", "customer_segment", "region"], as_index=False).agg(
        last_order=("order_date", "max"),
        first_order=("order_date", "min"),
        frequency=("order_id", "nunique"),
        monetary=("revenue", "sum"),
        avg_order_value=("revenue", "mean"),
        total_profit=("profit", "sum"),
    )
    rfm["recency_days"] = (snapshot_date - rfm["last_order"]).dt.days
    rfm["tenure_days"] = (rfm["last_order"] - rfm["first_order"]).dt.days
    # Churned = inactive for > 120 days
    rfm["is_churned"] = (rfm["recency_days"] > 120).astype(int)
    rfm["churn_status"] = np.where(rfm["is_churned"] == 1, "Churned (>120d)", "Active")

    # RFM value tier
    rfm["value_tier"] = pd.qcut(
        rfm["monetary"].rank(method="first"),
        q=3,
        labels=["Low Value", "Mid Value", "High Value"],
    )

    return df, rfm


def configure_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#F8FAFC",
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
        }
    )


def create_charts(df: pd.DataFrame, rfm: pd.DataFrame, monthly: pd.DataFrame, pivot_reg_cat: pd.DataFrame) -> None:
    configure_style()

    # 1. Monthly Revenue & Profit Trend with Rolling Avg
    fig, ax = plt.subplots(figsize=(13, 5.5))
    x = np.arange(len(monthly))
    ax.bar(x, monthly["revenue"] / 1000, color="#93C5FD", alpha=0.8, label="Monthly Revenue ($K)")
    ax.plot(x, monthly["revenue_rolling_3m"] / 1000, color="#1E3A8A", linewidth=2.5, marker="o", label="3-Month Rolling Avg ($K)")
    ax.plot(x, monthly["profit"] / 1000, color="#0D9488", linewidth=2.0, linestyle="--", marker="s", markersize=4, label="Monthly Profit ($K)")
    ax.set_xticks(x[::2])
    ax.set_xticklabels(monthly["year_month"].iloc[::2], rotation=40, ha="right")
    ax.set_title("Monthly E-Commerce Revenue, Rolling Trend & Profit (2024–2025)")
    ax.set_ylabel("Amount ($ Thousands)")
    ax.legend(frameon=True, facecolor="white")
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "01_monthly_revenue_trend.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. Pivot Table Heatmap: Region x Category Revenue
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    sns.heatmap(
        pivot_reg_cat / 1000,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        linewidths=1.0,
        linecolor="white",
        cbar_kws={"label": "Revenue ($ Thousands)"},
        ax=ax,
    )
    ax.set_title("Pivot Table: Revenue ($K) by Region × Product Category")
    ax.set_xlabel("Category")
    ax.set_ylabel("Region")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "02_segment_region_pivot_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3. Category Revenue & Profit Comparison
    cat_summary = df.groupby("category", as_index=False)[["revenue", "profit"]].sum().sort_values("revenue", ascending=False)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    cat_melt = cat_summary.melt(id_vars="category", value_vars=["revenue", "profit"], var_name="Metric", value_name="Amount")
    sns.barplot(data=cat_melt, x="category", y=cat_melt["Amount"] / 1000, hue="Metric", palette={"revenue": "#1E3A8A", "profit": "#0D9488"}, ax=ax)
    ax.set_title("Total Revenue & Profit by Product Category")
    ax.set_xlabel("Product Category")
    ax.set_ylabel("Amount ($ Thousands)")
    for container in ax.containers:
        ax.bar_label(container, fmt="$%.0fK", padding=3, fontsize=8.5)
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "03_category_revenue_profit.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 4. Customer Churn Analysis
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    churn_seg = rfm.groupby("customer_segment", as_index=False)["is_churned"].mean()
    churn_seg["churn_pct"] = churn_seg["is_churned"] * 100
    sns.barplot(data=churn_seg, x="customer_segment", y="churn_pct", palette=["#0D9488", "#F59E0B", "#DC2626"], hue="customer_segment", legend=False, ax=axes[0])
    axes[0].set_title("Churn Rate (%) by Customer Segment")
    axes[0].set_xlabel("Customer Segment")
    axes[0].set_ylabel("Churn Rate (%)")
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.1f%%", padding=3, fontsize=9)

    sns.histplot(data=rfm, x="recency_days", hue="churn_status", bins=24, palette={"Active": "#0D9488", "Churned (>120d)": "#DC2626"}, alpha=0.65, ax=axes[1])
    axes[1].axvline(120, color="#1E293B", linestyle="--", linewidth=1.8, label="120-Day Churn Threshold")
    axes[1].set_title("Customer Recency Distribution")
    axes[1].set_xlabel("Days Since Last Order")
    axes[1].set_ylabel("Number of Customers")
    axes[1].legend(frameon=True, facecolor="white")

    fig.suptitle("Customer Retention & Churn Risk Overview", fontsize=15, fontweight="bold", y=1.02)
    sns.despine(fig=fig)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "04_customer_churn_analysis.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    print("[INFO] Generating e-commerce dataset (3,000 orders)...")
    raw_df = generate_ecommerce_data(n_orders=3000, seed=42)
    raw_df.to_csv(OUTPUT_DIR / "ecommerce_sales_raw.csv", index=False)

    df, rfm = engineer_features(raw_df)
    df.to_csv(OUTPUT_DIR / "ecommerce_sales_enriched.csv", index=False)
    rfm.to_csv(OUTPUT_DIR / "customer_rfm_churn.csv", index=False)

    # Monthly trend calculations
    monthly = df.groupby("year_month", as_index=False).agg(
        orders=("order_id", "nunique"),
        revenue=("revenue", "sum"),
        profit=("profit", "sum"),
    ).sort_values("year_month")
    monthly["mom_growth_pct"] = (monthly["revenue"].pct_change() * 100).round(2)
    monthly["revenue_rolling_3m"] = monthly["revenue"].rolling(3, min_periods=1).mean().round(2)
    monthly.to_csv(OUTPUT_DIR / "monthly_trends.csv", index=False)

    # Pivot tables
    pivot_reg_cat = pd.pivot_table(df, values="revenue", index="region", columns="category", aggfunc="sum", fill_value=0).round(2)
    pivot_seg_q = pd.pivot_table(df, values="revenue", index="customer_segment", columns="quarter", aggfunc="sum", fill_value=0).round(2)
    pivot_reg_cat.to_csv(OUTPUT_DIR / "pivot_region_category.csv")
    pivot_seg_q.to_csv(OUTPUT_DIR / "pivot_segment_quarter.csv")

    # Summary KPIs
    total_rev = df["revenue"].sum()
    total_profit = df["profit"].sum()
    overall_margin = (total_profit / total_rev) * 100
    avg_order_val = df["revenue"].mean()
    churn_rate = rfm["is_churned"].mean() * 100
    rev_2024 = df.loc[df["year"] == 2024, "revenue"].sum()
    rev_2025 = df.loc[df["year"] == 2025, "revenue"].sum()
    yoy_growth = ((rev_2025 - rev_2024) / rev_2024) * 100

    top_cat = df.groupby("category")["revenue"].sum().idxmax()
    top_profit_cat = df.groupby("category")["profit"].sum().idxmax()
    top_region = df.groupby("region")["revenue"].sum().idxmax()
    top_seg = df.groupby("customer_segment")["revenue"].sum().idxmax()
    peak_month = monthly.loc[monthly["revenue"].idxmax(), "year_month"]
    peak_month_rev = monthly["revenue"].max()

    seg_summary = rfm.groupby("customer_segment").agg(
        customers=("customer_id", "count"),
        churn_rate_pct=("is_churned", lambda s: round(s.mean() * 100, 2)),
        total_revenue=("monetary", "sum"),
        avg_ltv=("monetary", "mean"),
    ).round(2)

    print("\n" + "=" * 70)
    print("KEY BUSINESS METRICS")
    print("=" * 70)
    print(f"Total Revenue:      ${total_rev:,.2f}")
    print(f"Total Profit:       ${total_profit:,.2f} ({overall_margin:.2f}% margin)")
    print(f"YoY Revenue Growth: {yoy_growth:+.2f}% (2024: ${rev_2024:,.0f} -> 2025: ${rev_2025:,.0f})")
    print(f"Avg Order Value:    ${avg_order_val:,.2f}")
    print(f"Customer Churn:     {churn_rate:.2f}% (>120 days inactive)")
    print(f"Top Category (Rev): {top_cat} | Top (Profit): {top_profit_cat}")
    print(f"Top Region:         {top_region} | Top Segment: {top_seg}")
    print(f"Peak Month:         {peak_month} (${peak_month_rev:,.2f})")

    create_charts(df, rfm, monthly, pivot_reg_cat)

    # Save Business Recommendations Report
    rec_path = OUTPUT_DIR / "business_recommendations.md"
    rec_md = f"""# Project 03: E-Commerce Sales Trend & Customer Churn Analysis

## Executive KPI Summary (2024–2025)
| Metric | Value |
|---|---|
| Total Orders | {len(df):,} |
| Unique Customers | {len(rfm):,} |
| Total Revenue | **${total_rev:,.2f}** |
| Total Profit | **${total_profit:,.2f}** ({overall_margin:.2f}% margin) |
| YoY Revenue Growth | **{yoy_growth:+.2f}%** (2024: ${rev_2024:,.0f} → 2025: ${rev_2025:,.0f}) |
| Average Order Value (AOV) | ${avg_order_val:,.2f} |
| Customer Churn Rate (>120d inactive) | **{churn_rate:.2f}%** |
| Peak Month | {peak_month} (${peak_month_rev:,.2f}) |

## Customer Segment & Churn Breakdown
{seg_summary.to_markdown()}

## Pivot Table: Revenue by Region × Category ($)
{pivot_reg_cat.to_markdown()}

## Pivot Table: Revenue by Customer Segment × Quarter ($)
{pivot_seg_q.to_markdown()}

## Actionable Business Recommendations
1. **Launch a 90-Day Win-Back Campaign Before Churn Hits 120 Days:**
   With **{churn_rate:.1f}%** of customers crossing the 120-day inactivity threshold, trigger automated email/SMS reminders at Day 60 and targeted 10% loyalty offers at Day 90 — prioritizing **High Value** customers first.
2. **Double Down on High-Margin Software & Top-Revenue {top_cat}:**
   **{top_cat}** leads total revenue while **{top_profit_cat}** delivers the strongest profit contribution. Bundle high-margin Software licenses or accessories alongside Electronics orders to lift overall profit margin above **{overall_margin:.1f}%**.
3. **Prepare Inventory & Ad Spend for Q4 Seasonality:**
   Revenue peaks sharply in **{peak_month}** (${peak_month_rev:,.0f}). Lock supplier inventory 6–8 weeks ahead of Q4 and front-load retargeting budgets in October before CPCs peak in late November.
4. **Replicate {top_region} Region Playbook & Protect {top_seg} Accounts:**
   **{top_region}** is the top-performing region and **{top_seg}** is the highest-revenue segment. Assign proactive account check-ins for Enterprise/SMB accounts whose recency exceeds 60 days.
5. **Optimize Discounting Discipline:**
   Deep discounts (20–25%) erode margin sharply on lower-margin categories. Cap blanket promos at 10–15% and reserve steeper discounts strictly for high-churn-risk retention offers or high-margin bundles.
"""
    rec_path.write_text(rec_md, encoding="utf-8")
    print(f"\n[DONE] Saved charts, CSVs, pivot tables, and recommendations to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
