
"""
Energy Demand Intelligence
Module: Forecast-Safe Feature Engineering

Prepares calendar and historical demand features for
24-hour Victorian electricity demand forecasting.

All predictors must be available at the forecast origin.
Realised future weather and demand are excluded.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import holidays


# Project configuration
BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"

INPUT_PATH = (
    PROCESSED_DIR / "energy_weather_hourly.parquet"
)

OUTPUT_PATH = (
    PROCESSED_DIR / "model_features.parquet"
)

EXPECTED_ROWS = 35064
TARGET = "demand_mw"

FEATURE_COLUMNS = [
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
    "month_sin",
    "month_cos",
    "is_weekend",
    "is_public_holiday",
    "forecast_horizon_hours",
    "demand_lag_24h",
    "demand_lag_48h",
    "demand_lag_168h",
    "previous_day_mean",
    "previous_day_max",
    "previous_week_mean"
]


def load_data():
    """Load and validate integrated hourly observations."""

    df = pd.read_parquet(INPUT_PATH)

    df["hour_start_aest"] = pd.to_datetime(
        df["hour_start_aest"]
    )

    df = df.sort_values(
        "hour_start_aest"
    ).reset_index(drop=True)

    if len(df) != EXPECTED_ROWS:
        raise ValueError("Unexpected observation count")

    if df["hour_start_aest"].isna().any():
        raise ValueError("Missing timestamps")

    if df["hour_start_aest"].duplicated().any():
        raise ValueError("Duplicate timestamps")

    if not df["hour_start_aest"].diff().dropna().eq(
        pd.Timedelta(hours=1)
    ).all():
        raise ValueError("Non-continuous hourly observations")

    if df["hour_start_aest"].min() != pd.Timestamp(
        "2022-01-01 00:00:00"
    ):
        raise ValueError("Unexpected first timestamp")

    if df["hour_start_aest"].max() != pd.Timestamp(
        "2025-12-31 23:00:00"
    ):
        raise ValueError("Unexpected last timestamp")

    if not np.isfinite(df[TARGET].to_numpy()).all():
        raise ValueError("Invalid electricity demand")

    print(f"Loaded observations: {len(df):,}")

    return df


def create_calendar_features(df):
    """Create predictable calendar and cyclical features."""

    local_time = (
        df["hour_start_aest"]
        .dt.tz_localize("Etc/GMT-10")
        .dt.tz_convert("Australia/Melbourne")
    )

    hour = local_time.dt.hour
    weekday = local_time.dt.day_of_week
    month = local_time.dt.month

    # Cyclical encoding of calendar variables.

    df["hour_sin"] = np.sin(
        2 * np.pi * hour / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * hour / 24
    )

    df["weekday_sin"] = np.sin(
        2 * np.pi * weekday / 7
    )

    df["weekday_cos"] = np.cos(
        2 * np.pi * weekday / 7
    )

    df["month_sin"] = np.sin(
        2 * np.pi * (month - 1) / 12
    )

    df["month_cos"] = np.cos(
        2 * np.pi * (month - 1) / 12
    )

    df["is_weekend"] = (
        weekday >= 5
    ).astype(int)

    # Victorian public holidays.

    victoria_holidays = holidays.Australia(
        subdiv="VIC",
        years=range(2022, 2027)
    )

    df["is_public_holiday"] = (
        local_time.dt.date
        .map(lambda date: int(date in victoria_holidays))
    )

    # Forecasts are issued at midnight fixed AEST.

    df["forecast_origin_aest"] = (
        df["hour_start_aest"].dt.floor("D")
    )

    # Horizon measured to the end of the target hour.

    df["forecast_horizon_hours"] = (
        df["hour_start_aest"].dt.hour + 1
    )

    print("Calendar and cyclical features created")

    return df


def create_demand_features(df):
    """Create historical features without future leakage."""

    # At midnight, all these historical demand observations
    # belong to completed hours of previous days.

    for lag in [24, 48, 168]:

        df[f"demand_lag_{lag}h"] = (
            df[TARGET].shift(lag)
        )

        source_time = (
            df["hour_start_aest"]
            - pd.Timedelta(hours=lag)
        )

        if not (
            source_time < df["forecast_origin_aest"]
        ).all():
            raise ValueError("Future demand leakage detected")

    # Daily historical demand summaries.

    daily = df.groupby("forecast_origin_aest").agg(
        mean_demand=(TARGET, "mean"),
        max_demand=(TARGET, "max")
    )

    # Shift by one day to exclude the forecast day itself.

    previous_day = daily.shift(1)

    previous_week = (
        daily["mean_demand"]
        .shift(1)
        .rolling(7, min_periods=7)
        .mean()
    )

    df["previous_day_mean"] = (
        df["forecast_origin_aest"]
        .map(previous_day["mean_demand"])
    )

    df["previous_day_max"] = (
        df["forecast_origin_aest"]
        .map(previous_day["max_demand"])
    )

    df["previous_week_mean"] = (
        df["forecast_origin_aest"]
        .map(previous_week)
    )

    print("Historical demand features created")
    print("Historical feature availability checks passed")

    return df


def prepare_model_dataset(df):
    """Select forecast-safe variables and assign data splits."""

    selected_columns = [
        "hour_start_aest",
        "forecast_origin_aest",
        TARGET
    ] + FEATURE_COLUMNS

    model_df = df[selected_columns].copy()

    rows_before = len(model_df)

    # The first seven days lack sufficient demand history.

    model_df = model_df.dropna().reset_index(drop=True)

    removed = rows_before - len(model_df)

    if removed != 168:
        raise ValueError(
            f"Expected 168 warm-up rows, removed {removed}"
        )

    print(f"Initial warm-up rows removed: {removed}")

    if not np.isfinite(
        model_df[FEATURE_COLUMNS + [TARGET]].to_numpy()
    ).all():
        raise ValueError("Invalid numerical features")

    if not model_df.groupby(
        "forecast_origin_aest"
    ).size().eq(24).all():
        raise ValueError("Incomplete forecast days")

    # Chronological split: never randomly shuffle time series.

    year = model_df["hour_start_aest"].dt.year

    model_df["split"] = np.select(
        [
            year <= 2023,
            year == 2024,
            year == 2025
        ],
        [
            "train",
            "validation",
            "test"
        ],
        default="invalid"
    )

    if model_df["split"].eq("invalid").any():
        raise ValueError("Unexpected split assignment")

    return model_df


def main():

    print("=" * 65)
    print("ENERGY DEMAND INTELLIGENCE")
    print("FORECAST-SAFE FEATURE ENGINEERING")
    print("=" * 65)

    df = load_data()

    df = create_calendar_features(df)

    df = create_demand_features(df)

    model_df = prepare_model_dataset(df)

    print("\nMODEL FEATURES")

    for number, feature in enumerate(
        FEATURE_COLUMNS, start=1
    ):
        print(f"{number:02d}. {feature}")

    print("\nDATASET SPLIT")

    for split in ["train", "validation", "test"]:

        subset = model_df[
            model_df["split"] == split
        ]

        print(
            f"{split.capitalize():12s}: "
            f"{len(subset):,} observations"
        )

        print(
            f"  From: {subset['hour_start_aest'].min()}"
        )

        print(
            f"  To:   {subset['hour_start_aest'].max()}"
        )

    print("\nFEATURE DATASET PREVIEW")

    preview_columns = [
        "hour_start_aest",
        TARGET,
        "demand_lag_24h",
        "demand_lag_168h",
        "previous_week_mean",
        "is_weekend",
        "is_public_holiday",
        "split"
    ]

    print(
        model_df[preview_columns]
        .head()
        .to_string(index=False)
    )

    model_df.to_parquet(
        OUTPUT_PATH,
        index=False
    )

    print("\n" + "=" * 65)
    print("FEATURE ENGINEERING COMPLETE")
    print("=" * 65)

    print(f"Total observations: {len(model_df):,}")
    print(f"Predictive features: {len(FEATURE_COLUMNS)}")
    print(f"Total columns: {len(model_df.columns)}")
    print(f"Missing values: {model_df.isna().sum().sum()}")
    print(f"Target variable: {TARGET}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
