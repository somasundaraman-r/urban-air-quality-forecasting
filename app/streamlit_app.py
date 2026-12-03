
import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "chennai_pm25_daily.csv"
FEATURES_PATH = ROOT / "data" / "forecasting_features.csv"
MODEL_DIR = ROOT / "models"
REPORT_PATH = ROOT / "reports" / "model_comparison.json"

FEATURES = [
    "pm25",
    "station_count",
    "total_measurements",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_7",
    "lag_14",
    "rolling_mean_3",
    "rolling_mean_7",
    "rolling_mean_14",
    "day_of_week",
    "month",
    "day_of_year"
]

st.set_page_config(
    page_title="Chennai Air Quality Forecast",
    page_icon="🌫️",
    layout="wide"
)


@st.cache_data
def load_data():
    daily = pd.read_csv(DATA_PATH, parse_dates=["period_start"])
    features = pd.read_csv(FEATURES_PATH, parse_dates=["period_start"])

    with open(REPORT_PATH, "r") as file:
        metrics = json.load(file)

    return daily, features, metrics


@st.cache_resource
def load_models():
    rf = joblib.load(MODEL_DIR / "random_forest.joblib")
    gb = joblib.load(MODEL_DIR / "gradient_boosting.joblib")
    return rf, gb


daily, features_df, metrics = load_data()
rf_model, gb_model = load_models()

st.title("Chennai Urban Air Quality Forecasting")
st.caption(
    "Historical PM2.5 analysis and next-day forecasting "
    "| Dataset: January–December 2024"
)

st.info(
    "This dashboard uses historical 2024 monitoring data. "
    "Forecasts are based on the final available observation, "
    "not live air-quality measurements."
)

# Dataset summary
latest = daily.iloc[-1]
average_pm25 = daily["pm25"].mean()
max_pm25 = daily["pm25"].max()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Daily observations", f"{len(daily):,}")
col2.metric("Average PM2.5", f"{average_pm25:.2f} µg/m³")
col3.metric("Maximum PM2.5", f"{max_pm25:.2f} µg/m³")
col4.metric("Stations (latest day)", int(latest["station_count"]))

st.divider()

# Historical trend
st.subheader("Historical PM2.5 Trend")

fig = px.line(
    daily,
    x="period_start",
    y="pm25",
    title="Daily average PM2.5 concentration",
    labels={
        "period_start": "Date",
        "pm25": "PM2.5 (µg/m³)"
    }
)

fig.update_layout(hovermode="x unified")
st.plotly_chart(fig, use_container_width=True)

# Monthly analysis
st.subheader("Monthly PM2.5 Summary")

monthly = (
    daily.set_index("period_start")["pm25"]
    .resample("ME")
    .agg(["mean", "max"])
    .reset_index()
)

monthly["Month"] = monthly["period_start"].dt.strftime("%b %Y")

monthly_fig = px.bar(
    monthly,
    x="Month",
    y="mean",
    title="Monthly average PM2.5",
    labels={"mean": "PM2.5 (µg/m³)", "Month": "Month"}
)

st.plotly_chart(monthly_fig, use_container_width=True)

st.divider()

# Model comparison
st.subheader("Model Performance Comparison")

metrics_df = pd.DataFrame(metrics).T.reset_index()
metrics_df = metrics_df.rename(columns={"index": "Model"})

st.dataframe(
    metrics_df.round(4),
    use_container_width=True,
    hide_index=True
)

mae_fig = px.bar(
    metrics_df,
    x="Model",
    y="mae",
    title="Mean Absolute Error (lower is better)",
    labels={"mae": "MAE (µg/m³)"}
)

st.plotly_chart(mae_fig, use_container_width=True)

st.caption(
    "The Naive Baseline predicts the next day's PM2.5 "
    "using the latest observed value."
)

st.divider()

# Holdout predictions
st.subheader("Actual vs Predicted — Test Period")

split_index = int(len(features_df) * 0.80)
test = features_df.iloc[split_index:].copy()

X_test = test[FEATURES]

prediction_model = st.selectbox(
    "Select forecasting model",
    ["Random Forest", "Gradient Boosting", "Naive Baseline"]
)

if prediction_model == "Random Forest":
    predictions = rf_model.predict(X_test)
elif prediction_model == "Gradient Boosting":
    predictions = gb_model.predict(X_test)
else:
    predictions = test["pm25"].to_numpy()

prediction_dates = test["period_start"] + pd.Timedelta(days=1)

prediction_df = pd.DataFrame({
    "Date": prediction_dates,
    "Actual": test["target"].to_numpy(),
    "Predicted": predictions
})

actual_fig = px.line(
    prediction_df,
    x="Date",
    y=["Actual", "Predicted"],
    title=f"{prediction_model}: Actual vs Predicted PM2.5",
    labels={"value": "PM2.5 (µg/m³)", "variable": "Series"}
)

st.plotly_chart(actual_fig, use_container_width=True)

mae = mean_absolute_error(
    prediction_df["Actual"],
    prediction_df["Predicted"]
)

rmse = mean_squared_error(
    prediction_df["Actual"],
    prediction_df["Predicted"]
) ** 0.5

metric1, metric2 = st.columns(2)
metric1.metric("Test MAE", f"{mae:.2f} µg/m³")
metric2.metric("Test RMSE", f"{rmse:.2f} µg/m³")

st.divider()

# Historical next-day forecast
st.subheader("Next-Day Forecast")

latest_features = features_df.iloc[[-1]][FEATURES]

rf_forecast = float(rf_model.predict(latest_features)[0])
gb_forecast = float(gb_model.predict(latest_features)[0])
naive_forecast = float(features_df.iloc[-1]["pm25"])

forecast_date = (
    features_df.iloc[-1]["period_start"] + pd.Timedelta(days=1)
)

forecast_col1, forecast_col2, forecast_col3 = st.columns(3)

forecast_col1.metric(
    "Random Forest",
    f"{rf_forecast:.2f} µg/m³"
)

forecast_col2.metric(
    "Gradient Boosting",
    f"{gb_forecast:.2f} µg/m³"
)

forecast_col3.metric(
    "Naive Baseline",
    f"{naive_forecast:.2f} µg/m³"
)

st.caption(
    f"Forecast date: {forecast_date:%d %B %Y}. "
    "These are historical backtest-style forecasts using the "
    "last available 2024 observation."
)

st.divider()

# Dataset details
with st.expander("Dataset details and limitations"):
    st.write("**Location:** Chennai, India")
    st.write("**Parameter:** PM2.5")
    st.write("**Unit:** µg/m³")
    st.write("**Period:** 1 January 2024 – 31 December 2024")
    st.write("**Daily observations:**", len(daily))
    st.write("**Monitoring stations:** 10 across the dataset")

    st.write(
        """
        **Limitations**
        - Only one year of historical observations is used.
        - The daily city-level value is a monitoring-network
          weighted average, not a population-weighted exposure estimate.
        - No meteorological variables are included.
        - Sudden pollution spikes remain difficult to predict.
        - Forecasts are experimental and are not live AQI readings.
        """
    )

st.caption("Urban Air Quality Forecasting | Machine Learning Portfolio Project")
