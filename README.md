# Employment Growth Prediction and Job Market Risk Analysis

**Developed by Shreya Jadhav**

An interactive dashboard that analyses employment and wages across 5 countries and 4 sectors,
forecasts employment for **2028 and 2030** with **Linear Regression**, and classifies each
country–sector into **Stable / Moderate Risk / High Risk** with **K-Nearest Neighbours (KNN)**.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The dashboard opens at http://localhost:8501.

## Dashboard tabs

| Tab | What you get |
|---|---|
| Overview | KPI cards, sector trends, job share, key findings, risk summary |
| Trends | Employment by sector or country, year-on-year change, growth heatmap |
| Forecast 2028–2030 | Forecast per sector with 95% range, R² and test error, what-if scenario slider |
| Risk Classification | Risk map, risk matrix, k selection, confusion matrix, live "try it" KNN classifier |
| Wages | Wage trends, wage growth, employment vs wage correlation |
| Career Advisor | Opportunity Score per sector with your own priorities |
| Data & Method | Data-quality report, workflow, CSV downloads |

## Results (sample dataset)

| Sector | 2023 | 2028 | 2030 | Change | Typical risk |
|---|---|---|---|---|---|
| IT | 15,577 K | 18,307 K | 19,638 K | +26.1% | Stable |
| Services | 64,766 K | 68,998 K | 70,928 K | +9.5% | Stable / Moderate |
| Manufacturing | 16,740 K | 16,831 K | 16,834 K | +0.6% | Moderate / High |
| Agriculture | 11,565 K | 9,585 K | 8,863 K | −23.4% | High |

Linear Regression R² 0.94–0.98 for trending sectors (Manufacturing is flat, so R² ≈ 0 but test error < 1%).
KNN: k = 3, leave-one-out accuracy 80% on 20 country–sector pairs.

## Files

```
app.py                         Streamlit dashboard
analysis.py                    Cleaning, features, Linear Regression, KNN
data/employment_raw_data.csv   Dataset the dashboard reads (replace with your own)
data/generate_sample_data.py   Creates the sample dataset
notebook/                      Analysis notebook (EDA + models)
docs/                          Project documentation (.docx) and screenshots
.streamlit/config.toml         Theme
requirements.txt               Libraries
```

## Using the original dataset

Replace `data/employment_raw_data.csv` with your file (columns: Year, Country, Sector,
Employment, Wages, Source), or upload it from the sidebar. Everything recalculates.
