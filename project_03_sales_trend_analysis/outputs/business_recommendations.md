# Project 03: E-Commerce Sales Trend & Customer Churn Analysis

## Executive KPI Summary (2024–2025)
| Metric | Value |
|---|---|
| Total Orders | 3,000 |
| Unique Customers | 632 |
| Total Revenue | **$1,266,084.99** |
| Total Profit | **$415,673.09** (32.83% margin) |
| YoY Revenue Growth | **+2.41%** (2024: $625,517 → 2025: $640,568) |
| Average Order Value (AOV) | $422.03 |
| Customer Churn Rate (>120d inactive) | **45.57%** |
| Peak Month | 2024-12 ($88,350.82) |

## Customer Segment & Churn Breakdown
| customer_segment   |   customers |   churn_rate_pct |   total_revenue |   avg_ltv |
|:-------------------|------------:|-----------------:|----------------:|----------:|
| Consumer           |         330 |            52.42 |          334051 |   1012.27 |
| Enterprise         |          89 |            33.71 |          473157 |   5316.37 |
| SMB                |         213 |            39.91 |          458878 |   2154.36 |

## Pivot Table: Revenue by Region × Category ($)
| region   |   Accessories |   Apparel |   Electronics |   Home & Office |   Software |
|:---------|--------------:|----------:|--------------:|----------------:|-----------:|
| East     |       13458   |   30819.2 |        124179 |         52913.6 |    47661.8 |
| North    |       24289.1 |   38082.7 |        178000 |         70901.4 |    73293.1 |
| South    |       22757.7 |   32273.4 |        148588 |         49654.2 |    50471.6 |
| West     |       17044.1 |   36597.7 |        154840 |         48600.9 |    51659.6 |

## Pivot Table: Revenue by Customer Segment × Quarter ($)
| customer_segment   |   2024-Q1 |   2024-Q2 |   2024-Q3 |   2024-Q4 |   2025-Q1 |   2025-Q2 |   2025-Q3 |   2025-Q4 |
|:-------------------|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|
| Consumer           |   25066.2 |   33994   |   43111.8 |   62169.1 |   33129.6 |   50226.3 |   40082.1 |   46271.5 |
| Enterprise         |   42035.3 |   59512.4 |   51578.8 |   82568.8 |   49419.1 |   59468.5 |   50956.9 |   77616.8 |
| SMB                |   39639.5 |   51856.9 |   55919.3 |   78064.9 |   49249.8 |   61456.8 |   51210.2 |   71480.3 |

## Actionable Business Recommendations
1. **Launch a 90-Day Win-Back Campaign Before Churn Hits 120 Days:**
   With **45.6%** of customers crossing the 120-day inactivity threshold, trigger automated email/SMS reminders at Day 60 and targeted 10% loyalty offers at Day 90 — prioritizing **High Value** customers first.
2. **Double Down on High-Margin Software & Top-Revenue Electronics:**
   **Electronics** leads total revenue while **Software** delivers the strongest profit contribution. Bundle high-margin Software licenses or accessories alongside Electronics orders to lift overall profit margin above **32.8%**.
3. **Prepare Inventory & Ad Spend for Q4 Seasonality:**
   Revenue peaks sharply in **2024-12** ($88,351). Lock supplier inventory 6–8 weeks ahead of Q4 and front-load retargeting budgets in October before CPCs peak in late November.
4. **Replicate North Region Playbook & Protect Enterprise Accounts:**
   **North** is the top-performing region and **Enterprise** is the highest-revenue segment. Assign proactive account check-ins for Enterprise/SMB accounts whose recency exceeds 60 days.
5. **Optimize Discounting Discipline:**
   Deep discounts (20–25%) erode margin sharply on lower-margin categories. Cap blanket promos at 10–15% and reserve steeper discounts strictly for high-churn-risk retention offers or high-margin bundles.
