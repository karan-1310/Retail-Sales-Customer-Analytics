
import pandas as pd, numpy as np, os, matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

customers = pd.read_csv(os.path.join(DATA_DIR, "customers.csv"), parse_dates=["join_date"])
orders = pd.read_csv(os.path.join(DATA_DIR, "orders.csv"), parse_dates=["order_date"])

orders["month"] = orders["order_date"].dt.to_period("M").dt.to_timestamp()
kpi = orders.groupby("month").agg(
    orders=("order_id","nunique"),
    revenue=("revenue","sum"),
    quantity=("quantity","sum"),
    avg_order_value=("revenue","mean")
).reset_index()

fig = plt.figure(figsize=(10,5))
plt.plot(kpi["month"], kpi["revenue"])
plt.title("Monthly Revenue"); plt.xlabel("Month"); plt.ylabel("Revenue")
fig.savefig(os.path.join(OUT_DIR,"01_monthly_revenue.png"), bbox_inches="tight"); plt.close(fig)

top_cat = orders.groupby("category")["revenue"].sum().sort_values(ascending=False)
fig = plt.figure(figsize=(8,5))
top_cat.plot(kind="bar")
plt.title("Revenue by Category"); plt.xlabel("Category"); plt.ylabel("Revenue")
fig.savefig(os.path.join(OUT_DIR,"02_revenue_by_category.png"), bbox_inches="tight"); plt.close(fig)

snapshot_date = orders["order_date"].max() + pd.Timedelta(days=1)
rfm = orders.groupby("customer_id").agg({
    "order_date": lambda x: (snapshot_date - x.max()).days,
    "order_id":"count",
    "revenue":"sum"
}).rename(columns={"order_date":"recency","order_id":"frequency","revenue":"monetary"})
rfm["R"] = pd.qcut(rfm["recency"], 5, labels=[5,4,3,2,1]).astype(int)
rfm["F"] = pd.qcut(rfm["frequency"].rank(method="first"), 5, labels=[1,2,3,4,5]).astype(int)
rfm["M"] = pd.qcut(rfm["monetary"].rank(method="first"), 5, labels=[1,2,3,4,5]).astype(int)
rfm["RFM_Score"] = rfm["R"]*100 + rfm["F"]*10 + rfm["M"]

fig = plt.figure(figsize=(8,5))
rfm["RFM_Score"].value_counts().sort_index().plot(kind="line")
plt.title("RFM Score Distribution"); plt.xlabel("RFM Score"); plt.ylabel("Count")
fig.savefig(os.path.join(OUT_DIR,"03_rfm_distribution.png"), bbox_inches="tight"); plt.close(fig)

scaler = StandardScaler()
X = scaler.fit_transform(rfm[["recency","frequency","monetary"]])
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
rfm["cluster"] = kmeans.fit_predict(X)
seg = rfm.groupby("cluster")[["recency","frequency","monetary"]].mean().sort_values("monetary", ascending=False)

fig = plt.figure(figsize=(8,5))
seg["monetary"].plot(kind="bar")
plt.title("Avg Monetary by Cluster"); plt.xlabel("Cluster"); plt.ylabel("Monetary")
fig.savefig(os.path.join(OUT_DIR,"04_cluster_monetary.png"), bbox_inches="tight"); plt.close(fig)

monthly_rev = kpi[["month","revenue"]].set_index("month").asfreq("MS")
monthly_rev["ma3"] = monthly_rev["revenue"].rolling(3).mean()
last = monthly_rev.index.max()
future_idx = pd.date_range(last + pd.offsets.MonthBegin(1), periods=3, freq="MS")
forecast_vals = [monthly_rev["ma3"].iloc[-1]]*3
fc = pd.Series(forecast_vals, index=future_idx, name="forecast")
fig = plt.figure(figsize=(10,5))
plt.plot(monthly_rev.index, monthly_rev["revenue"], label="Revenue")
plt.plot(monthly_rev.index, monthly_rev["ma3"], label="MA(3)")
plt.plot(fc.index, fc.values, label="Forecast", linestyle="--")
plt.legend(); plt.title("Revenue with MA(3) Forecast (Next 3 Months)"); plt.xlabel("Month"); plt.ylabel("Revenue")
fig.savefig(os.path.join(OUT_DIR,"05_forecast_ma3.png"), bbox_inches="tight"); plt.close(fig)

pivot = orders.pivot_table(index="region", columns="category", values="revenue", aggfunc="sum")
fig = plt.figure(figsize=(8,5))
plt.imshow(pivot, aspect="auto")
plt.xticks(range(len(pivot.columns)), pivot.columns, rotation=45, ha="right")
plt.yticks(range(len(pivot.index)), pivot.index)
plt.title("Region vs Category Revenue (Heatmap)"); plt.xlabel("Category"); plt.ylabel("Region"); plt.colorbar()
fig.savefig(os.path.join(OUT_DIR,"06_region_category_heatmap.png"), bbox_inches="tight"); plt.close(fig)

rfm.reset_index().to_csv(os.path.join(OUT_DIR,"rfm_scores.csv"), index=False)
seg.reset_index().to_csv(os.path.join(OUT_DIR,"clusters_summary.csv"), index=False)
kpi.to_csv(os.path.join(OUT_DIR,"monthly_kpis.csv"), index=False)

insights = []
top_cat_name = (orders.groupby("category")["revenue"].sum().sort_values(ascending=False).index[0])
insights.append(f"Top category by revenue: {top_cat_name}.")
worst_region = (orders.groupby("region")["revenue"].sum().sort_values().index[0])
insights.append(f"Lowest revenue region: {worst_region}.")
growth_last_3m = kpi["revenue"].tail(3).pct_change().mean()
insights.append(f"Avg revenue growth (last 3 months): {growth_last_3m:.2%}.")
with open(os.path.join(OUT_DIR,"executive_summary.txt"), "w") as f:
    f.write("\n".join(insights))
