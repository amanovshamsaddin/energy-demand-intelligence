
"""
Energy Demand Intelligence
Module: Historical Weather Data Acquisition

Downloads ERA5 historical weather data using the
Open-Meteo API and aligns it with AEMO market time.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import requests


BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw" / "weather"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

API_URL = "https://archive-api.open-meteo.com/v1/archive"

LATITUDE = -37.8136
LONGITUDE = 144.9631

START_YEAR = 2022
END_YEAR = 2025
EXPECTED_ROWS = 35064

VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "shortwave_radiation"
]


def download_year(year):
    """Acquire one calendar year of weather data."""

    raw_path = RAW_DIR / f"melbourne_weather_{year}.json"

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": f"{year - 1}-12-31",
        "end_date": f"{year}-12-31",
        "hourly": ",".join(VARIABLES),
        "models": "era5",
        "timezone": "GMT",
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh"
    }

    if raw_path.exists():

        print(f"[CACHED] Weather data for {year}")

        payload = json.loads(
            raw_path.read_text(encoding="utf-8")
        )

    else:

        print(f"[DOWNLOADING] Weather data for {year}")

        response = requests.get(
            API_URL,
            params=params,
            timeout=120
        )

        response.raise_for_status()
        payload = response.json()

        raw_path.write_text(
            json.dumps(payload),
            encoding="utf-8"
        )

    if "hourly" not in payload:
        raise ValueError(f"No hourly weather data for {year}")

    df = pd.DataFrame(payload["hourly"])

    # Convert UTC into fixed AEST (UTC+10).
    # Do not apply Melbourne daylight saving time.

    df["hour_start_aest"] = (
        pd.to_datetime(df["time"], utc=True)
        .dt.tz_convert("Etc/GMT-10")
        .dt.tz_localize(None)
    )

    df = df.drop(columns="time")

    # Retain exactly one AEMO calendar year.

    df = df[
        (df["hour_start_aest"] >= pd.Timestamp(f"{year}-01-01"))
        &
        (df["hour_start_aest"] < pd.Timestamp(f"{year + 1}-01-01"))
    ].copy()

    df = df.rename(columns={
        "temperature_2m": "temperature_c",
        "relative_humidity_2m": "humidity_pct",
        "wind_speed_10m": "wind_speed_kmh",
        "shortwave_radiation": "solar_previous_hour_wm2"
    })

    print(f"[SUCCESS] {year}: {len(df):,} hourly observations")

    return df


def validate_weather(df):
    """Check completeness and numerical validity."""

    if len(df) != EXPECTED_ROWS:
        raise ValueError("Unexpected weather observation count")

    if df.isna().any().any():
        raise ValueError("Missing weather values detected")

    if df["hour_start_aest"].duplicated().any():
        raise ValueError("Duplicate weather timestamps")

    expected = pd.date_range(
        start="2022-01-01 00:00:00",
        end="2025-12-31 23:00:00",
        freq="h"
    )

    actual = pd.DatetimeIndex(df["hour_start_aest"])

    if len(expected.difference(actual)) != 0:
        raise ValueError("Missing expected weather timestamps")

    if len(actual.difference(expected)) != 0:
        raise ValueError("Unexpected weather timestamps")

    numeric = df.select_dtypes(include="number")

    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Non-finite weather values detected")

    if not df["humidity_pct"].between(0, 100).all():
        raise ValueError("Invalid humidity values detected")

    print("All weather data validation checks passed")


def main():

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("ENERGY DEMAND INTELLIGENCE")
    print("HISTORICAL WEATHER DATA ACQUISITION")
    print("=" * 60)

    frames = []

    for year in range(START_YEAR, END_YEAR + 1):
        frames.append(download_year(year))

    weather = pd.concat(
        frames,
        ignore_index=True
    )

    weather = weather.sort_values(
        "hour_start_aest"
    ).reset_index(drop=True)

    validate_weather(weather)

    output_path = PROCESSED_DIR / "weather_hourly.csv"

    weather.to_csv(output_path, index=False)

    print("\nWEATHER DATA PREVIEW")
    print(weather.head().to_string(index=False))

    print("\nDESCRIPTIVE STATISTICS")

    print(
        weather.select_dtypes(include="number")
        .describe()
        .round(2)
        .to_string()
    )

    print("\n" + "=" * 60)
    print("WEATHER DATA ACQUISITION COMPLETE")
    print("=" * 60)

    print(f"Total observations: {len(weather):,}")
    print(f"First timestamp: {weather['hour_start_aest'].min()}")
    print(f"Last timestamp:  {weather['hour_start_aest'].max()}")
    print(f"Missing values:  {weather.isna().sum().sum()}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
