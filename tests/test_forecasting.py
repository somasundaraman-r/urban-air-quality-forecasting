
from pathlib import Path
import json

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DAILY_PATH = ROOT / "data" / "chennai_pm25_daily.csv"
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


def test_daily_dataset():
    df = pd.read_csv(DAILY_PATH, parse_dates=["period_start"])

    assert len(df) == 366
    assert df["pm25"].notna().all()
    assert df["period_start"].is_monotonic_increasing
    assert df["period_start"].is_unique


def test_forecasting_features():
    df = pd.read_csv(FEATURES_PATH, parse_dates=["period_start"])

    assert len(df) == 351
    assert all(column in df.columns for column in FEATURES)
    assert df["target"].notna().all()


def test_next_day_target_alignment():
    daily = pd.read_csv(DAILY_PATH, parse_dates=["period_start"])
    features = pd.read_csv(FEATURES_PATH, parse_dates=["period_start"])

    actual_values = daily.set_index("period_start")["pm25"]

    expected_targets = features["period_start"].map(
        lambda date: actual_values.get(
            date + pd.Timedelta(days=1)
        )
    )

    assert expected_targets.notna().all()

    pd.testing.assert_series_equal(
        features["target"].reset_index(drop=True),
        expected_targets.reset_index(drop=True),
        check_names=False,
        check_exact=False,
        rtol=1e-5
    )


def test_chronological_split():
    df = pd.read_csv(FEATURES_PATH, parse_dates=["period_start"])

    split_index = int(len(df) * 0.80)

    train = df.iloc[:split_index]
    test = df.iloc[split_index:]

    assert len(train) == 280
    assert len(test) == 71
    assert train["period_start"].max() < test["period_start"].min()


def test_model_artifacts():
    rf_path = MODEL_DIR / "random_forest.joblib"
    gb_path = MODEL_DIR / "gradient_boosting.joblib"

    assert rf_path.exists()
    assert gb_path.exists()

    rf = joblib.load(rf_path)
    gb = joblib.load(gb_path)

    df = pd.read_csv(FEATURES_PATH)
    sample = df[FEATURES].head(5)

    assert len(rf.predict(sample)) == 5
    assert len(gb.predict(sample)) == 5


def test_model_comparison_report():
    assert REPORT_PATH.exists()

    with open(REPORT_PATH, "r") as file:
        report = json.load(file)

    assert "Naive Baseline" in report
    assert "Random Forest" in report
    assert "Gradient Boosting" in report

    for metrics in report.values():
        assert "mae" in metrics
        assert "rmse" in metrics
        assert "r2" in metrics
