# Chennai Urban Air Quality Forecasting

A small forecasting project that analyses daily PM2.5 measurements for Chennai and compares two regression models with a simple persistence baseline.

The repository includes a Streamlit dashboard for historical trends, holdout-period comparisons and a next-day prediction based on the final feature row in the supplied dataset.

## What the project does

- Prepares daily PM2.5 observations from station-level measurements.
- Aggregates station values using the reported measurement counts as weights.
- Builds lag, rolling-average and calendar features.
- Compares Random Forest and Gradient Boosting regressors against a naive baseline.
- Uses a chronological 80/20 train-test split.
- Displays historical observations and model comparisons in Streamlit.

## Repository structure

```text
app/        Streamlit dashboard
data/       Daily observations and generated forecasting features
models/     Saved Random Forest and Gradient Boosting models
reports/    Model comparison metrics
src/        Data preparation, feature engineering and training scripts
tests/      Dataset, feature alignment and model artifact checks
```

## Data

The supplied dataset contains daily Chennai PM2.5 observations for 2024. The preprocessing script retrieves station-level measurements from the XKDR air-quality API and aggregates them by date. The daily PM2.5 value is calculated as a measurement-count-weighted mean.

The API download requires an `XKDR_API_KEY` environment variable. The repository also includes the prepared CSV files, so the feature engineering, training, tests and dashboard can use the committed data without downloading it again.

## Setup

Python 3.10 or later is recommended.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Rebuild the dataset (optional)

Set your API key in the current PowerShell session:

```powershell
$env:XKDR_API_KEY = "your_api_key"
python src/preprocessing.py
```

Do not commit API keys or place them directly in source files.

## Generate features and train models

Run these commands from the repository root:

```powershell
python src/feature_engineering.py
python src/train.py
```

The training script writes model files to `models/` and evaluation metrics to `reports/model_comparison.json`.

## Run the dashboard

```powershell
streamlit run app/streamlit_app.py
```

## Run tests

```powershell
python -m pytest -q
```

## Evaluation notes

The split preserves time order: the earlier 80% of feature rows are used for training and the later 20% for testing. The naive baseline predicts the next day's PM2.5 value using the latest observed PM2.5 value.

Reported MAE, RMSE and R-squared values describe this particular holdout period. They are not evidence of performance on other years, locations or live conditions. The supplied evaluation is a single chronological holdout, not a rolling-origin or multi-year validation study.

## Limitations

- The supplied observations cover one calendar year only.
- The project does not include weather, traffic or other external predictors.
- The city-level series is a monitoring-network weighted average, not a population-weighted exposure estimate.
- A missing or irregular date can invalidate lag interpretation; feature generation now stops when it detects duplicate or non-daily dates.
- The dashboard's final displayed prediction corresponds to the next date after the last feature-row observation. It should not be interpreted as a live AQI reading or public-health advice.

## Scope

This is an educational and portfolio project for exploring time-series feature engineering and baseline model comparison. It is not a production air-quality warning service.
