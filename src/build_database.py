
"""
Energy Demand Intelligence
Module: Data Transformation and Database Construction

Creates validated five-minute and hourly electricity
datasets and stores them in a DuckDB analytical database.
"""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


# Project configuration
BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw" / "aemo"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

DATABASE_PATH = PROCESSED_DIR / "energy.duckdb"

EXPECTED_FILES = 48
EXPECTED_RAW_ROWS = 420768
EXPECTED_HOURLY_ROWS = 35064


def load_data():
    """Combine the original monthly AEMO datasets."""

    files = sorted(RAW_DIR.glob("*.CSV"))

    if len(files) != EXPECTED_FILES:
        raise ValueError(f"Expected 48 files, found {len(files)}")

    frames = []

    for file in files:
        monthly_df = pd.read_csv(file)
        monthly_df["SOURCE_FILE"] = file.name
        frames.append(monthly_df)

    df = pd.concat(frames, ignore_index=True)

    print(f"Loaded {len(files)} CSV files")
    print(f"Combined observations: {len(df):,}")

    return df


def clean_and_validate(df):
    """Standardise column names and validate data quality."""

    df = df.rename(columns={
        "REGION": "region",
        "SETTLEMENTDATE": "settlement_time_aest",
        "TOTALDEMAND": "demand_mw",
        "RRP": "price_aud_mwh",
        "PERIODTYPE": "period_type",
        "SOURCE_FILE": "source_file"
    })

    df["settlement_time_aest"] = pd.to_datetime(
        df["settlement_time_aest"],
        format="%Y/%m/%d %H:%M:%S",
        errors="raise"
    )

    df = df.sort_values(
        "settlement_time_aest"
    ).reset_index(drop=True)

    if len(df) != EXPECTED_RAW_ROWS:
        raise ValueError("Unexpected number of observations")

    if df.isna().any().any():
        raise ValueError("Missing values detected")

    if df["settlement_time_aest"].duplicated().any():
        raise ValueError("Duplicate timestamps detected")

    if not df["region"].eq("VIC1").all():
        raise ValueError("Unexpected region detected")

    if not np.isfinite(
        df[["demand_mw", "price_aud_mwh"]].to_numpy()
    ).all():
        raise ValueError("Non-finite numerical values detected")

    if (df["demand_mw"] <= 0).any():
        raise ValueError("Invalid electricity demand detected")

    expected_timestamps = pd.date_range(
        start="2022-01-01 00:05:00",
        end="2026-01-01 00:00:00",
        freq="5min"
    )

    actual_timestamps = pd.DatetimeIndex(
        df["settlement_time_aest"]
    )

    if not actual_timestamps.equals(expected_timestamps):
        raise ValueError("Unexpected timestamp coverage")

    print("All raw data validation checks passed")

    return df


def aggregate_hourly(df):
    """Convert five-minute observations into hourly records."""

    working_df = df.copy()

    # AEMO timestamps represent interval endings.
    # Subtract five minutes to obtain interval starts.
    # All timestamps remain in fixed AEST (UTC+10).
    working_df["hour_start_aest"] = (
        working_df["settlement_time_aest"]
        - pd.Timedelta(minutes=5)
    ).dt.floor("h")

    working_df["negative_price"] = (
        working_df["price_aud_mwh"] < 0
    ).astype(int)

    hourly = working_df.groupby(
        "hour_start_aest",
        as_index=False
    ).agg(
        demand_mw=("demand_mw", "mean"),
        peak_demand_mw=("demand_mw", "max"),
        min_demand_mw=("demand_mw", "min"),
        price_aud_mwh=("price_aud_mwh", "mean"),
        max_price_aud_mwh=("price_aud_mwh", "max"),
        min_price_aud_mwh=("price_aud_mwh", "min"),
        negative_price_intervals=("negative_price", "sum"),
        observations=("demand_mw", "size")
    )

    hourly.insert(1, "region", "VIC1")

    if len(hourly) != EXPECTED_HOURLY_ROWS:
        raise ValueError("Unexpected hourly observation count")

    if not hourly["observations"].eq(12).all():
        raise ValueError("Incomplete hourly intervals detected")

    print(f"Hourly observations created: {len(hourly):,}")
    print("All hourly intervals contain 12 observations")

    return hourly


def save_database(raw, hourly):
    """Store both datasets in a persistent DuckDB database."""

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    with duckdb.connect(str(DATABASE_PATH)) as con:

        con.register("raw_dataframe", raw)
        con.register("hourly_dataframe", hourly)

        con.execute("""
            CREATE OR REPLACE TABLE demand_5min AS
            SELECT * FROM raw_dataframe
        """)

        con.execute("""
            CREATE OR REPLACE TABLE demand_hourly AS
            SELECT * FROM hourly_dataframe
        """)

        print("\nDATABASE TABLES")
        print(con.execute("SHOW TABLES").df().to_string(index=False))

        print("\nHOURLY DATASET PREVIEW")
        print(
            con.execute("""
                SELECT *
                FROM demand_hourly
                ORDER BY hour_start_aest
                LIMIT 5
            """).df().round(2).to_string(index=False)
        )

        print("\nDATABASE VALIDATION")
        print(
            con.execute("""
                SELECT
                    COUNT(*) AS total_hours,
                    MIN(hour_start_aest) AS first_hour,
                    MAX(hour_start_aest) AS last_hour,
                    ROUND(AVG(demand_mw), 2) AS avg_demand_mw,
                    ROUND(MAX(peak_demand_mw), 2) AS peak_demand_mw,
                    ROUND(AVG(price_aud_mwh), 2) AS avg_price
                FROM demand_hourly
            """).df().to_string(index=False)
        )

    print(f"\nDatabase saved to: {DATABASE_PATH}")

    size_mb = DATABASE_PATH.stat().st_size / 1024**2
    print(f"Database size: {size_mb:.2f} MB")


def main():
    print("=" * 65)
    print("ENERGY DEMAND INTELLIGENCE")
    print("DATA TRANSFORMATION AND DATABASE CONSTRUCTION")
    print("=" * 65)

    raw = load_data()
    raw = clean_and_validate(raw)
    hourly = aggregate_hourly(raw)

    save_database(raw, hourly)

    print("\n" + "=" * 65)
    print("DATABASE CONSTRUCTION COMPLETE")
    print("=" * 65)


if __name__ == "__main__":
    main()
