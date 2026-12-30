# Project 01: Titanic Exploratory Data Analysis Report

## 1. Dataset Overview
- **Raw shape:** 891 rows × 15 columns
- **Cleaned shape:** 784 rows × 17 columns
- **Duplicates removed:** 107
- **Missing values remaining:** 0
- **Overall survival rate:** **41.20%**

## 2. Numeric Summary Statistics (`describe()`)
|       |   survived |   pclass |    age |   sibsp |   parch |   fare |
|:------|-----------:|---------:|-------:|--------:|--------:|-------:|
| count |     891    |   891    | 714    |  891    |  891    | 891    |
| mean  |       0.38 |     2.31 |  29.7  |    0.52 |    0.38 |  32.2  |
| std   |       0.49 |     0.84 |  14.53 |    1.1  |    0.81 |  49.69 |
| min   |       0    |     1    |   0.42 |    0    |    0    |   0    |
| 25%   |       0    |     2    |  20.12 |    0    |    0    |   7.91 |
| 50%   |       0    |     3    |  28    |    0    |    0    |  14.45 |
| 75%   |       1    |     3    |  38    |    1    |    0    |  31    |
| max   |       1    |     3    |  80    |    8    |    6    | 512.33 |

## 3. Missing Values Handled (Before Cleaning)
|             |   missing_count |   missing_pct |
|:------------|----------------:|--------------:|
| deck        |             688 |         77.22 |
| age         |             177 |         19.87 |
| embarked    |               2 |          0.22 |
| embark_town |               2 |          0.22 |

Cleaning strategy:
- Dropped `deck` column (high missingness > 60%).
- Imputed `age` using median grouped by `(pclass, sex)`.
- Imputed `embarked` and `embark_town` using the mode.
- Removed exact duplicate rows.

## 4. Grouping & Aggregation Insights

### Survival by Sex
| sex    |   passengers |   survivors |   survival_rate |   avg_age |   avg_fare |
|:-------|-------------:|------------:|----------------:|----------:|-----------:|
| female |          293 |         217 |           74.06 |     27.64 |      46.15 |
| male   |          491 |         106 |           21.59 |     30.84 |      27.89 |

### Survival by Passenger Class
|   pclass |   passengers |   survivors |   survival_rate |   avg_age |   median_fare |
|---------:|-------------:|------------:|----------------:|----------:|--------------:|
|        1 |          214 |         135 |           63.08 |     38.33 |         60.29 |
|        2 |          165 |          84 |           50.91 |     29.89 |         18.75 |
|        3 |          405 |         104 |           25.68 |     24.96 |          8.05 |

### Survival by Age Group
| age_group           |   passengers |   survival_rate |   avg_fare |
|:--------------------|-------------:|----------------:|-----------:|
| Child (0-12)        |           68 |           57.35 |      31.72 |
| Teen (13-18)        |           67 |           44.78 |      34.52 |
| Young Adult (19-35) |          415 |           40.24 |      29.51 |
| Adult (36-55)       |          194 |           38.66 |      44.69 |
| Senior (56+)        |           40 |           30    |      45.68 |

### Survival by Embarkation Town
| embark_town   |   passengers |   survival_rate |   avg_fare |
|:--------------|-------------:|----------------:|-----------:|
| Cherbourg     |          155 |           58.06 |      63.71 |
| Queenstown    |           59 |           33.9  |      14.56 |
| Southampton   |          570 |           37.37 |      28.91 |

### Survival by Fare Quartile
| fare_quartile   |   passengers |   survival_rate |   min_fare |   max_fare |
|:----------------|-------------:|----------------:|-----------:|-----------:|
| Q1 (Lowest)     |          196 |           22.96 |       0    |       8.05 |
| Q2 (Low-Mid)    |          196 |           34.69 |       8.05 |      15.9  |
| Q3 (Mid-High)   |          196 |           45.92 |      15.9  |      34.02 |
| Q4 (Highest)    |          196 |           61.22 |      34.38 |     512.33 |

## 5. Key Statistical Takeaways
1. **Gender was the strongest survival factor:** Female passengers survived at a dramatically higher rate (74.06%) than male passengers (21.59%).
2. **Socio-economic class mattered strongly:** 1st class passengers had the highest survival rate (63.08%), followed by 2nd class (50.91%), then 3rd class (25.68%).
3. **Fare correlates with survival:** Passengers in the highest fare quartile (Q4) had a survival rate of 61.22% vs. 22.96% in Q1.
4. **Children fared better than adults:** Children (0–12) achieved a survival rate of 57.35%.
