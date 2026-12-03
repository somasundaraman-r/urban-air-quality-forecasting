
import io
import os
from pathlib import Path

import pandas as pd
import requests


API_URL = "https://airquality.xkdr.org/v1/measurements"


def download_data():
    api_key = os.getenv("XKDR_API_KEY")

    if not api_key:
        raise RuntimeError(
            "XKDR_API_KEY environment variable is missing. "
            "Set it before running this script."
        )

    params = {
        "city": "Chennai",
        "parameter": "PM2.5",
        "start": "2024-01-01",
        "end": "2024-12-31",
        "agg": "daily",
        "format": "csv"
    }

    response = requests.get(
        API_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        params=params,
        timeout=60
    )

    response.raise_for_status()

    df = pd.read_csv(io.StringIO(response.text))

    print("Dataset downloaded successfully")
    print("Shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())
    print("\nFirst five rows:")
    print(df.head().to_string(index=False))

    return df


def prepare_daily_data(df):
    print("\nDATASET QUALITY CHECK")
    print("-" * 40)

    print("Number of stations:", df["station_id"].nunique())

    print("\nRecords per station:")
    print(df["station_id"].value_counts().to_string())

    print("\nDate range:")
    print("Start:", df["period_start"].min())
    print("End:", df["period_start"].max())

    print("\nMissing values:")
    print(df.isnull().sum().to_string())

    print("\nDuplicate station-date records:")
    print(
        df.duplicated(
            subset=["station_id", "period_start"]
        ).sum()
    )

    print("\nDaily measurement statistics:")
    print(df["mean"].describe().round(2).to_string())

    print("\nUnique measurement units:")
    print(df["unit"].unique())

    df["period_start"] = pd.to_datetime(df["period_start"])

    df["weighted_mean"] = df["mean"] * df["n"]

    daily = (
        df.groupby("period_start")
        .agg(
            weighted_total=("weighted_mean", "sum"),
            total_measurements=("n", "sum"),
            station_count=("station_id", "nunique")
        )
        .reset_index()
    )

    daily["pm25"] = (
        daily["weighted_total"] / daily["total_measurements"]
    )

    daily = daily[
        [
            "period_start",
            "pm25",
            "station_count",
            "total_measurements"
        ]
    ]

    daily = daily.sort_values("period_start").reset_index(drop=True)

    expected_dates = pd.date_range(
        start=daily["period_start"].min(),
        end=daily["period_start"].max(),
        freq="D"
    )

    missing_dates = expected_dates.difference(daily["period_start"])

    print("\nDAILY TIME SERIES")
    print("-" * 40)
    print("Shape:", daily.shape)
    print(
        "Date range:",
        daily["period_start"].min(),
        "to",
        daily["period_start"].max()
    )
    print("Missing dates:", len(missing_dates))
    print("Minimum stations reporting:", daily["station_count"].min())
    print("Maximum stations reporting:", daily["station_count"].max())

    print("\nFirst five daily records:")
    print(daily.head().to_string(index=False))

    return daily


def main():
    df = download_data()
    daily = prepare_daily_data(df)

    output_path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "chennai_pm25_daily.csv"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(output_path, index=False)

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
