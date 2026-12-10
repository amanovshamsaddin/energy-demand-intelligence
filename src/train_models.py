
"""
Energy Demand Intelligence
Module: Machine Learning Model Training

Compares statistical benchmarks and machine learning
models for 24-hour Victorian electricity demand forecasting.

Model selection uses 2024 validation data.
Final evaluation uses 2025 test data.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score
)

from feature_engineering import FEATURE_COLUMNS, TARGET


# Project configuration
BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

INPUT_PATH = PROCESSED_DIR / "model_features.parquet"

RANDOM_STATE = 42

BASELINES = {
    "Previous-Day Naive": "demand_lag_24h",
    "Seasonal Naive": "demand_lag_168h"
}


def load_data():
    """Load prepared features and chronological splits."""

    df = pd.read_parquet(INPUT_PATH)

    df = df.sort_values(
        "hour_start_aest"
    ).reset_index(drop=True)

    train = df[df["split"] == "train"].copy()

    validation = df[
        df["split"] == "validation"
    ].copy()

    test = df[df["split"] == "test"].copy()

    if len(train) != 17352:
        raise ValueError("Unexpected training dataset size")

    if len(validation) != 8784:
        raise ValueError("Unexpected validation dataset size")

    if len(test) != 8760:
        raise ValueError("Unexpected testing dataset size")

    print(f"Training observations:   {len(train):,}")
    print(f"Validation observations: {len(validation):,}")
    print(f"Testing observations:    {len(test):,}")

    return train, validation, test


def calculate_metrics(name, data, predictions):
    """Evaluate hourly and daily peak forecasting accuracy."""

    actual = data[TARGET].to_numpy()
    predicted = np.asarray(predictions)

    if not np.isfinite(predicted).all():
        raise ValueError("Invalid model predictions")

    daily = pd.DataFrame({
        "forecast_day": data["forecast_origin_aest"].to_numpy(),
        "actual": actual,
        "predicted": predicted
    })

    daily_peaks = daily.groupby("forecast_day").agg(
        actual_peak=("actual", "max"),
        predicted_peak=("predicted", "max")
    )

    return {
        "model": name,

        "mae_mw": mean_absolute_error(
            actual, predicted
        ),

        "rmse_mw": np.sqrt(
            mean_squared_error(actual, predicted)
        ),

        "mape_pct": mean_absolute_percentage_error(
            actual, predicted
        ) * 100,

        "r2": r2_score(
            actual, predicted
        ),

        "peak_mae_mw": mean_absolute_error(
            daily_peaks["actual_peak"],
            daily_peaks["predicted_peak"]
        )
    }


def create_models():
    """Define reproducible machine learning models."""

    return {

        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=160,
            max_depth=16,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=250,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=RANDOM_STATE
        )
    }


def compare_models(train, validation):
    """Compare all models using validation data only."""

    results = []
    validation_predictions = {}

    X_train = train[FEATURE_COLUMNS]
    y_train = train[TARGET]

    X_validation = validation[FEATURE_COLUMNS]

    # Evaluate simple forecasting benchmarks.

    for name, column in BASELINES.items():

        predictions = validation[column].to_numpy()

        validation_predictions[name] = predictions

        metrics = calculate_metrics(
            name, validation, predictions
        )

        results.append(metrics)

        print(
            f"[COMPLETE] {name} | "
            f"MAE: {metrics['mae_mw']:.2f} MW"
        )

    # Train machine learning models.

    models = create_models()

    for name, model in models.items():

        print(f"\n[TRAINING] {name}...", flush=True)

        model.fit(X_train, y_train)

        predictions = model.predict(X_validation)

        validation_predictions[name] = predictions

        metrics = calculate_metrics(
            name, validation, predictions
        )

        results.append(metrics)

        print(
            f"[COMPLETE] {name} | "
            f"MAE: {metrics['mae_mw']:.2f} MW"
        )

    leaderboard = pd.DataFrame(results)

    leaderboard = leaderboard.sort_values(
        "mae_mw"
    ).reset_index(drop=True)

    return leaderboard, models, validation_predictions


def final_evaluation(best_name, models, train,
                     validation, test):
    """Refit the selected model and evaluate on test data."""

    combined = pd.concat(
        [train, validation],
        ignore_index=True
    )

    final_model = None

    if best_name in BASELINES:

        selected_predictions = (
            test[BASELINES[best_name]].to_numpy()
        )

    else:

        print(
            f"\n[REFITTING] {best_name} "
            f"using {len(combined):,} observations..."
        )

        final_model = clone(models[best_name])

        final_model.fit(
            combined[FEATURE_COLUMNS],
            combined[TARGET]
        )

        selected_predictions = final_model.predict(
            test[FEATURE_COLUMNS]
        )

    results = []

    for name, column in BASELINES.items():

        results.append(
            calculate_metrics(
                name,
                test,
                test[column].to_numpy()
            )
        )

    if best_name not in BASELINES:

        results.append(
            calculate_metrics(
                best_name,
                test,
                selected_predictions
            )
        )

    test_metrics = pd.DataFrame(results)

    test_metrics = test_metrics.sort_values(
        "mae_mw"
    ).reset_index(drop=True)

    # Export forecasts for downstream analysis.

    forecast = test[[
        "hour_start_aest",
        "forecast_origin_aest",
        "forecast_horizon_hours",
        TARGET
    ]].copy()

    forecast = forecast.rename(columns={
        TARGET: "actual_demand_mw"
    })

    forecast["predicted_demand_mw"] = (
        selected_predictions
    )

    forecast["previous_day_naive_mw"] = (
        test["demand_lag_24h"].to_numpy()
    )

    forecast["seasonal_naive_mw"] = (
        test["demand_lag_168h"].to_numpy()
    )

    forecast["error_mw"] = (
        forecast["actual_demand_mw"]
        - forecast["predicted_demand_mw"]
    )

    forecast["absolute_error_mw"] = (
        forecast["error_mw"].abs()
    )

    forecast["model"] = best_name

    # Store model and metadata together.

    model_package = {
        "model_name": best_name,
        "model": final_model,
        "baseline_column": BASELINES.get(best_name),
        "feature_columns": FEATURE_COLUMNS,
        "target": TARGET,
        "forecast_horizon_hours": 24,
        "forecast_timezone": "Fixed AEST (UTC+10)",
        "training_end": "2024-12-31 23:00:00"
    }

    return test_metrics, forecast, model_package


def main():

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("ENERGY DEMAND INTELLIGENCE")
    print("MACHINE LEARNING MODEL TRAINING")
    print("=" * 65)

    train, validation, test = load_data()

    print("\nVALIDATION MODEL COMPARISON")

    leaderboard, models, validation_predictions = (
        compare_models(train, validation)
    )

    print("\n" + "=" * 65)
    print("VALIDATION LEADERBOARD — 2024")
    print("=" * 65)

    print(
        leaderboard.round(4)
        .to_string(index=False)
    )

    best_name = leaderboard.iloc[0]["model"]

    print(f"\nSELECTED MODEL: {best_name}")

    # Preserve validation predictions for future analysis.

    validation_output = validation[[
        "hour_start_aest",
        "forecast_origin_aest",
        "forecast_horizon_hours",
        TARGET
    ]].copy()

    validation_output = validation_output.rename(
        columns={TARGET: "actual_demand_mw"}
    )

    validation_output["predicted_demand_mw"] = (
        validation_predictions[best_name]
    )

    validation_output["model"] = best_name

    # Final evaluation using 2025 data.

    test_metrics, forecasts, model_package = (
        final_evaluation(
            best_name,
            models,
            train,
            validation,
            test
        )
    )

    print("\n" + "=" * 65)
    print("FINAL TEST RESULTS — 2025")
    print("=" * 65)

    print(
        test_metrics.round(4)
        .to_string(index=False)
    )

    selected_mae = test_metrics.loc[
        test_metrics["model"] == best_name,
        "mae_mw"
    ].iloc[0]

    previous_day_mae = test_metrics.loc[
        test_metrics["model"] == "Previous-Day Naive",
        "mae_mw"
    ].iloc[0]

    seasonal_mae = test_metrics.loc[
        test_metrics["model"] == "Seasonal Naive",
        "mae_mw"
    ].iloc[0]

    print("\nBENCHMARK IMPROVEMENTS")

    print(
        "MAE improvement vs previous-day naive: "
        f"{100 * (1 - selected_mae / previous_day_mae):.2f}%"
    )

    print(
        "MAE improvement vs seasonal naive: "
        f"{100 * (1 - selected_mae / seasonal_mae):.2f}%"
    )

    # Save all deliverables.

    leaderboard.to_csv(
        REPORT_DIR / "validation_metrics.csv",
        index=False
    )

    test_metrics.to_csv(
        REPORT_DIR / "test_metrics.csv",
        index=False
    )

    validation_output.to_parquet(
        PROCESSED_DIR / "validation_predictions.parquet",
        index=False
    )

    forecasts.to_parquet(
        PROCESSED_DIR / "test_predictions.parquet",
        index=False
    )

    joblib.dump(
        model_package,
        MODEL_DIR / "best_model.joblib"
    )

    print("\n" + "=" * 65)
    print("MODEL TRAINING COMPLETE")
    print("=" * 65)

    print(f"Selected model: {best_name}")
    print(f"Final test MAE: {selected_mae:.2f} MW")
    print(f"Test predictions: {len(forecasts):,}")

    print("\nSaved files:")

    print("reports/validation_metrics.csv")
    print("reports/test_metrics.csv")
    print("data/processed/validation_predictions.parquet")
    print("data/processed/test_predictions.parquet")
    print("models/best_model.joblib")


if __name__ == "__main__":
    main()
