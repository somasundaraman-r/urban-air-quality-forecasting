import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "forecasting_features.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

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
    "day_of_year",
]


def train_models():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH, parse_dates=["period_start"])
    if len(df) < 2:
        raise ValueError("At least two feature rows are required for a chronological split.")

    split_index = int(len(df) * 0.80)
    train = df.iloc[:split_index].copy()
    test = df.iloc[split_index:].copy()

    X_train = train[FEATURES]
    y_train = train["target"]
    X_test = test[FEATURES]
    y_test = test["target"]

    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=2,
            loss="huber",
            random_state=42,
        ),
    }

    results = {}
    naive_predictions = test["pm25"].to_numpy()
    results["Naive Baseline"] = {
        "mae": mean_absolute_error(y_test, naive_predictions),
        "rmse": np.sqrt(mean_squared_error(y_test, naive_predictions)),
        "r2": r2_score(y_test, naive_predictions),
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        results[name] = {
            "mae": mean_absolute_error(y_test, predictions),
            "rmse": np.sqrt(mean_squared_error(y_test, predictions)),
            "r2": r2_score(y_test, predictions),
        }
        filename = f"{name.lower().replace(' ', '_')}.joblib"
        joblib.dump(model, MODEL_DIR / filename)

    formatted_results = {
        name: {
            metric: round(float(value), 4)
            for metric, value in metrics.items()
        }
        for name, metrics in results.items()
    }

    with open(REPORT_DIR / "model_comparison.json", "w", encoding="utf-8") as file:
        json.dump(formatted_results, file, indent=4)

    comparison = pd.DataFrame(formatted_results).T.sort_values("mae")
    print("\nMODEL EVALUATION")
    print("-" * 50)
    print("Training rows:", len(train))
    print("Testing rows:", len(test))
    print("Predictors:", len(FEATURES))
    print(
        "Test prediction dates:",
        test["period_start"].min() + pd.Timedelta(days=1),
        "to",
        test["period_start"].max() + pd.Timedelta(days=1),
    )
    print("\nModel comparison (lower MAE/RMSE is better):")
    print(comparison.to_string())
    return comparison


def inspect_predictions():
    df = pd.read_csv(DATA_PATH, parse_dates=["period_start"])
    split_index = int(len(df) * 0.80)
    test = df.iloc[split_index:].copy()

    X_test = test[FEATURES]
    y_test = test["target"]
    rf = joblib.load(MODEL_DIR / "random_forest.joblib")
    gb = joblib.load(MODEL_DIR / "gradient_boosting.joblib")

    comparison = pd.DataFrame(
        {
            "Date": test["period_start"] + pd.Timedelta(days=1),
            "Actual": y_test,
            "Naive": test["pm25"],
            "Random Forest": rf.predict(X_test),
            "Gradient Boosting": gb.predict(X_test),
        }
    )
    comparison["Naive Error"] = (comparison["Actual"] - comparison["Naive"]).abs()
    comparison["RF Error"] = (
        comparison["Actual"] - comparison["Random Forest"]
    ).abs()
    comparison["GB Error"] = (
        comparison["Actual"] - comparison["Gradient Boosting"]
    ).abs()

    print("\nPREDICTION INSPECTION")
    print("-" * 70)
    display = comparison.head(15).copy()
    numeric_columns = display.select_dtypes(include="number").columns
    display[numeric_columns] = display[numeric_columns].round(2)
    print(display.to_string(index=False))

    print("\nAVERAGE ABSOLUTE ERROR")
    print(comparison[["Naive Error", "RF Error", "GB Error"]].mean().round(2))


if __name__ == "__main__":
    train_models()
    inspect_predictions()
