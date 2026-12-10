
"""
Energy Demand Intelligence
Module: AEMO Data Quality Assessment

Inspects historical electricity demand and price data
for completeness, consistency and potential anomalies.
"""

from pathlib import Path

import pandas as pd
import numpy as np


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "raw" / "aemo"

EXPECTED_FILES = 48
EXPECTED_ROWS = 420768

EXPECTED_COLUMNS = {
    "REGION",
    "SETTLEMENTDATE",
    "TOTALDEMAND",
    "RRP",
}


def print_section(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def inspect_aemo_data():

    files = sorted(DATA_DIR.glob("*.CSV"))

    if not files:
        raise FileNotFoundError("No AEMO CSV files found.")

    frames = []

    for file in files:
        monthly_df = pd.read_csv(file)

        if not EXPECTED_COLUMNS.issubset(monthly_df.columns):
            raise ValueError(f"Unexpected columns in {file.name}")

        monthly_df["SOURCE_FILE"] = file.name
        frames.append(monthly_df)

    df = pd.concat(frames, ignore_index=True)

    # 1. Dataset overview
    print_section("1. DATASET OVERVIEW")

    print(f"CSV files found:    {len(files)}")
    print(f"Expected files:     {EXPECTED_FILES}")
    print(f"Total observations: {len(df):,}")
    print(f"Expected rows:      {EXPECTED_ROWS:,}")
    print(f"Total columns:      {len(df.columns)}")
    print(f"Memory usage:       {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

    # 2. Columns and data types
    print_section("2. COLUMNS AND DATA TYPES")

    print(df.dtypes.to_string())

    # 3. Preview
    print_section("3. FIRST FIVE OBSERVATIONS")

    print(df.head().to_string(index=False))

    # 4. Missing values
    print_section("4. MISSING VALUES")

    missing = pd.DataFrame({
        "Missing": df.isna().sum(),
        "Percentage": (
            df.isna().mean() * 100
        ).round(4)
    })

    print(missing.to_string())

    # 5. Convert and validate timestamps
    print_section("5. TIMESTAMP VALIDATION")

    df["SETTLEMENTDATE"] = pd.to_datetime(
        df["SETTLEMENTDATE"],
        errors="coerce"
    )

    invalid_dates = df["SETTLEMENTDATE"].isna().sum()

    print(f"Invalid timestamps: {invalid_dates:,}")
    print(f"First observation:  {df['SETTLEMENTDATE'].min()}")
    print(f"Last observation:   {df['SETTLEMENTDATE'].max()}")

    # 6. Duplicate records
    print_section("6. DUPLICATE RECORDS")

    exact_duplicates = df.drop(
        columns="SOURCE_FILE"
    ).duplicated().sum()

    duplicate_keys = df.duplicated(
        subset=["REGION", "SETTLEMENTDATE"]
    ).sum()

    print(f"Exact duplicate rows: {exact_duplicates:,}")
    print(f"Duplicate timestamps within region: {duplicate_keys:,}")

    # 7. Time interval consistency
    print_section("7. TIME INTERVAL CONSISTENCY")

    timestamps = (
        df["SETTLEMENTDATE"]
        .dropna()
        .drop_duplicates()
        .sort_values()
    )

    intervals = timestamps.diff().dropna()

    print("Most common time intervals:")
    print(intervals.value_counts().head(10).to_string())

    expected_timestamps = pd.date_range(
        start="2022-01-01 00:05:00",
        end="2026-01-01 00:00:00",
        freq="5min"
    )

    missing_timestamps = expected_timestamps.difference(
        pd.DatetimeIndex(timestamps)
    )

    unexpected_timestamps = pd.DatetimeIndex(
        timestamps
    ).difference(expected_timestamps)

    print(f"\nMissing expected timestamps: {len(missing_timestamps):,}")
    print(f"Unexpected timestamps:       {len(unexpected_timestamps):,}")

    # 8. Region validation
    print_section("8. REGION VALIDATION")

    print(df["REGION"].value_counts(dropna=False).to_string())

    # 9. Numerical data quality
    print_section("9. NUMERICAL DATA QUALITY")

    for column in ["TOTALDEMAND", "RRP"]:

        numeric_values = pd.to_numeric(
            df[column], errors="coerce"
        )

        print(f"\n{column}:")
        print(f"Missing or invalid: {numeric_values.isna().sum():,}")
        print(f"Infinite values:    {np.isinf(numeric_values).sum():,}")

        df[column] = numeric_values

    # 10. Descriptive statistics
    print_section("10. DESCRIPTIVE STATISTICS")

    print(
        df[["TOTALDEMAND", "RRP"]]
        .describe(percentiles=[0.01, 0.05, 0.95, 0.99])
        .round(2)
        .to_string()
    )

    # 11. Potential anomalies
    print_section("11. POTENTIAL ANOMALIES")

    print(f"Negative demand records: {(df['TOTALDEMAND'] < 0).sum():,}")
    print(f"Zero demand records:     {(df['TOTALDEMAND'] == 0).sum():,}")
    print(f"Negative price records:  {(df['RRP'] < 0).sum():,}")
    print(f"Prices above $1,000:     {(df['RRP'] > 1000).sum():,}")

    # 12. Annual coverage
    print_section("12. ANNUAL DATA COVERAGE")

    df["YEAR"] = (
        df["SETTLEMENTDATE"] - pd.Timedelta(minutes=5)
    ).dt.year

    annual_summary = df.groupby("YEAR").agg(
        observations=("TOTALDEMAND", "size"),
        average_demand_mw=("TOTALDEMAND", "mean"),
        peak_demand_mw=("TOTALDEMAND", "max"),
        average_price=("RRP", "mean"),
        maximum_price=("RRP", "max")
    )

    print(annual_summary.round(2).to_string())

    print_section("DATA INSPECTION COMPLETE")

    print("Original CSV files remain unchanged.")


if __name__ == "__main__":
    inspect_aemo_data()
