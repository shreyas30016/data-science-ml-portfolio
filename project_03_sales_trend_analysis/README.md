# Project 03: Customer Churn / Sales Trend Analysis

![Project 03 Screenshot](screenshot.png)

## Requirements Covered
- Feature engineering & date extraction (`year`, `month`, `quarter`, `day_of_week`, `is_weekend`, revenue, profit, margin, RFM metrics, churn flag)
- Pivot tables (`region × category`, `customer_segment × quarter`) and MoM / 3-month rolling trend calculations
- Actionable business recommendations summary backed by KPIs and charts

## Run
```powershell
py sales_trend_analysis.py
```

## Outputs (`outputs/`)
- `ecommerce_sales_raw.csv`, `ecommerce_sales_enriched.csv`, `customer_rfm_churn.csv`
- `monthly_trends.csv`, `pivot_region_category.csv`, `pivot_segment_quarter.csv`
- `01_monthly_revenue_trend.png` .. `04_customer_churn_analysis.png`
- `business_recommendations.md`
