import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import streamlit as st

st.set_page_config(page_title="Notebook Dashboard", layout="wide")
st.title("Kết quả phân tích từ Notebook")

# --- BẮT ĐẦU CODE BAN ĐẦU ---
# Cell 1: Import libraries & load dataset
df_raw = pd.read_csv("Data/Data.csv")

# Cell 2: Remove duplicates
df_raw = df_raw.drop_duplicates().copy()

# Cell 3: Convert numeric columns
num_cols = [
    "order_value_usd",
    "delivery_distance_km",
    "estimated_prep_time_min",
    "actual_delivery_time_min",
    "total_fulfillment_time_min",
    "estimated_restaurant_net_margin_usd",
    "logistics_friction_index",
    "customer_rating",
]
for col in num_cols:
    if col in df_raw.columns:
        df_raw[col] = pd.to_numeric(df_raw[col], errors="coerce")

# Cell 4: Drop missing values in numeric columns
df_num = df_raw.dropna(subset=[c for c in num_cols if c in df_raw.columns]).copy()

# Cell 5: Filter extreme outliers using IQR on total_fulfillment_time_min
q1 = df_num["total_fulfillment_time_min"].quantile(0.25)
q3 = df_num["total_fulfillment_time_min"].quantile(0.75)
iqr = q3 - q1
df_clean = df_num[df_num["total_fulfillment_time_min"] <= q3 + 3 * iqr].copy()

# Cell 6: Filter positive delivery distance & feature engineering
df_deliv = df_clean[df_clean["delivery_distance_km"] > 0].copy()
df_deliv["distance_tier"] = np.where(
    df_deliv["delivery_distance_km"] >= 5.0, "Xa (>=5km)", "Gần (<5km)"
)
df_deliv["margin_per_km"] = (
    df_deliv["estimated_restaurant_net_margin_usd"] / df_deliv["delivery_distance_km"]
)

# Cell 7: Summary by metro_city
city_summary = (
    df_deliv.groupby("metro_city", as_index=False)
    .agg(
        total_orders=("order_id", "count"),
        avg_fulfillment_min=("total_fulfillment_time_min", "mean"),
        avg_margin_usd=("estimated_restaurant_net_margin_usd", "mean"),
        avg_rating=("customer_rating", "mean"),
    )
    .sort_values(by="avg_fulfillment_min", ascending=False)
)

# Cell 8: Summary by weather_condition & plot
weather_summary = (
    df_num.groupby("weather_condition", as_index=False)
    .agg(avg_fulfillment_min=("total_fulfillment_time_min", "mean"))
    .sort_values(by="avg_fulfillment_min", ascending=False)
)

fig_weather, ax = plt.subplots(figsize=(8, 4))
ax.barh(weather_summary["weather_condition"], weather_summary["avg_fulfillment_min"])
ax.invert_yaxis()
ax.set_title("Thời gian hoàn tất đơn trung bình theo thời tiết")
ax.set_xlabel("Thời gian hoàn tất trung bình (phút)")
ax.set_ylabel("Thời tiết")
plt.tight_layout()

# --- MÔ HÌNH 1: HỒI QUY ĐƠN BIẾN (Simple Linear Regression) ---
X1 = df_deliv[["delivery_distance_km"]]
y1 = df_deliv["total_fulfillment_time_min"]

X1_train, X1_test, y1_train, y1_test = train_test_split(
    X1, y1, test_size=0.2, random_state=42
)

model_1 = LinearRegression()
model_1.fit(X1_train, y1_train)
y1_pred = model_1.predict(X1_test)

mae_1 = mean_absolute_error(y1_test, y1_pred)
rmse_1 = np.sqrt(mean_squared_error(y1_test, y1_pred))
r2_1 = r2_score(y1_test, y1_pred)

fig_m1, ax1 = plt.subplots(figsize=(8, 4))
sns.scatterplot(x=X1_test["delivery_distance_km"], y=y1_test, alpha=0.4, label="Thực tế", ax=ax1)
ax1.plot(X1_test["delivery_distance_km"], y1_pred, color="red", label="Đường hồi quy")
ax1.set_title("Mô hình 1: Khoảng cách giao hàng vs. Thời gian hoàn tất")
ax1.set_xlabel("Khoảng cách giao hàng (km)")
ax1.set_ylabel("Thời gian hoàn tất (phút)")
ax1.legend()
plt.tight_layout()

corr_cols = [
    "delivery_distance_km",
    "estimated_prep_time_min",
    "logistics_friction_index",
    "total_fulfillment_time_min",
    "order_value_usd",
    "estimated_restaurant_net_margin_usd",
]

corr_matrix = df_deliv[corr_cols].corr(method="pearson")

fig_hm, ax_hm = plt.subplots(figsize=(8, 6))
sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    ax=ax_hm,
)
ax_hm.set_title("Pearson Correlation Heatmap")
plt.tight_layout()
# --- KẾT THÚC CODE BAN ĐẦU ---

# --- HIỂN THỊ STREAMLIT ---
st.subheader("1. Tổng hợp theo thành phố (city_summary)")
st.dataframe(city_summary, use_container_width=True)

st.subheader("2. Tổng hợp theo thời tiết (weather_summary)")
st.dataframe(weather_summary, use_container_width=True)

st.subheader("3. Biểu đồ thời gian hoàn tất đơn trung bình theo thời tiết")
st.pyplot(fig_weather)

st.subheader("4. Dữ liệu đã làm sạch (df_deliv)")
st.dataframe(df_deliv, use_container_width=True)

st.divider()
st.subheader("5. Mô hình 1: Hồi quy đơn biến (delivery_distance_km)")
c1, c2, c3 = st.columns(3)
c1.metric("MAE", f"{mae_1:.2f}")
c2.metric("RMSE", f"{rmse_1:.2f}")
c3.metric("R² Score", f"{r2_1:.4f}")
st.write(f"**Slope:** {model_1.coef_[0]:.4f} | **Intercept:** {model_1.intercept_:.4f}")
st.pyplot(fig_m1)

st.divider()
st.subheader("6. Pearson Correlation Heatmap")
st.pyplot(fig_hm)