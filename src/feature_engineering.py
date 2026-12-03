from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "chennai_pm25_daily.csv"
OUTPUT_PATH = ROOT / "data" / "forecasting_features.csv"


def create_features():
    df = pd.read_csv(DATA_PATH, parse_dates=["period_start"])
    df = df.sort_values("period_start").reset_index(drop=True)

    if df["period_start"].duplicated().any():
        raise ValueError("Duplicate dates found. Expected one daily record per date.")

    date_gaps = df["period_start"].diff().dropna()
    if not date_gaps.eq(pd.Timedelta(days=1)).all():
        raise ValueError(
            "The input data contains missing or irregular dates. "
            "Resolve the date gaps before creating lag features."
        )

    if df["pm25"].isna().any():
        raise ValueError("PM2.5 values contain missing observations.")

    # Historical lag features
    for lag in [1, 2, 3, 7, 14]:
        df[f"lag_{lag}"] = df["pm25"].shift(lag)

    # Rolling statistics use only previously observed values
    for window in [3, 7, 14]:
        df[f"rolling_mean_{window}"] = (
            df["pm25"].shift(1).rolling(window).mean()
        )

    # Calendar features for the prediction date
    next_date = df["period_start"] + pd.Timedelta(days=1)
    df["day_of_week"] = next_date.dt.dayofweek
    df["month"] = next_date.dt.month
    df["day_of_year"] = next_date.dt.dayofyear

    # Predict the next day's PM2.5
    df["target"] = df["pm25"].shift(-1)

    # Remove rows without sufficient historical data or target
    df = df.dropna().reset_index(drop=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    feature_count = df.drop(columns=["period_start", "target"]).shape[1]

    print("FEATURE ENGINEERING COMPLETED")
    print("-" * 40)
    print("Dataset shape:", df.shape)
    print("Features:", feature_count)
    print(
        "First prediction date:",
        df["period_start"].iloc[0] + pd.Timedelta(days=1),
    )
    print(
        "Last prediction date:",
        df["period_start"].iloc[-1] + pd.Timedelta(days=1),
    )
    print("\nColumns:")
    print(df.columns.tolist())
    print("\nFirst five rows:")
    print(df.head().to_string(index=False))

    return df


if __name__ == "__main__":
    create_features()
