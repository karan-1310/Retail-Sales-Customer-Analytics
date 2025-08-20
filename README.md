# Retail Sales & Customer Analytics

**Objective:** Turn raw transactions into decisions: KPI tracking, customer segmentation, and short-term forecasting.

## Why this is useful (one line)
_Gives leadership a clear view of revenue trends, key customer cohorts, and a short-term demand outlook to plan campaigns and inventory._

## Methods (at a glance)
- **RFM** scoring → customer value and lifecycle
- **K-Means** on RFM → 4 segments for targeted campaigns
- **MA(3)** forecast → next-quarter revenue baseline
- **Region × Category** heatmap → portfolio allocation

## How to run
```bash
pip install -r requirements.txt
python src/run_analysis.py
```
Outputs are saved in `outputs/`:
- `01_monthly_revenue.png`, `02_revenue_by_category.png`
- `03_rfm_distribution.png`, `04_cluster_monetary.png`
- `05_forecast_ma3.png`, `06_region_category_heatmap.png`
- `rfm_scores.csv`, `clusters_summary.csv`, `monthly_kpis.csv`
- `executive_summary.txt`

## Interview highlights
- Why RFM is intuitive for business teams
- Why **K=4** (interpretability & segment balance)
- **MA(3)** as a reasonable baseline forecast before ARIMA/ES
