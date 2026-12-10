
"""
Energy Demand Intelligence
Module: Electricity and Weather Data Integration

Combines AEMO electricity market data with ERA5
historical weather data using timestamp-based SQL joins.
"""

from pathlib import Path

import duckdb
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Project configuration
BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
DATABASE_PATH = PROCESSED_DIR / "energy.duckdb"
WEATHER_PATH = PROCESSED_DIR / "weather_hourly.csv"
CHART_DIR = BASE_DIR / "assets" / "charts"

EXPECTED_ROWS = 35064


def integrate_data():
    """Join electricity and weather observations."""

    weather = pd.read_csv(
        WEATHER_PATH,
        parse_dates=["hour_start_aest"]
    )

    print(f"Weather observations: {len(weather):,}")

    if len(weather) != EXPECTED_ROWS:
        raise ValueError("Unexpected weather observation count")

    if weather["hour_start_aest"].duplicated().any():
        raise ValueError("Duplicate weather timestamps")

    if weather.isna().any().any():
        raise ValueError("Missing weather data")

    with duckdb.connect(str(DATABASE_PATH)) as con:

        con.register("weather_dataframe", weather)

        electricity_count = con.execute("""
            SELECT COUNT(*)
            FROM main.demand_hourly
        """).fetchone()[0]

        print(f"Electricity observations: {electricity_count:,}")

        if electricity_count != EXPECTED_ROWS:
            raise ValueError("Unexpected electricity observation count")

        # Join the two datasets on their AEST timestamps.

        integrated = con.execute("""
            SELECT
                e.*,
                w.temperature_c,
                w.humidity_pct,
                w.wind_speed_kmh,
                w.solar_previous_hour_wm2
            FROM main.demand_hourly AS e
            LEFT JOIN weather_dataframe AS w
                ON e.hour_start_aest = w.hour_start_aest
            ORDER BY e.hour_start_aest
        """).df()

        # Validate before saving.

        if len(integrated) != EXPECTED_ROWS:
            raise ValueError("Unexpected joined dataset size")

        if integrated["hour_start_aest"].duplicated().any():
            raise ValueError("Duplicate integrated timestamps")

        if integrated.isna().any().any():
            raise ValueError("Missing values after SQL join")

        print("All integration validation checks passed")

        con.register("integrated_dataframe", integrated)

        # Create persistent analytical tables.

        con.execute("BEGIN TRANSACTION")

        try:
            con.execute("""
                CREATE OR REPLACE TABLE weather_hourly AS
                SELECT * FROM weather_dataframe
            """)

            con.execute("""
                CREATE OR REPLACE TABLE energy_weather_hourly AS
                SELECT * FROM integrated_dataframe
            """)

            con.execute("COMMIT")

        except Exception:
            con.execute("ROLLBACK")
            raise

        con.unregister("weather_dataframe")
        con.unregister("integrated_dataframe")

        print("\nDATABASE TABLES")

        print(
            con.execute("SHOW TABLES")
            .df()
            .to_string(index=False)
        )

    # Export an efficient analytical dataset.

    output_path = PROCESSED_DIR / "energy_weather_hourly.parquet"

    integrated.to_parquet(
        output_path,
        index=False
    )

    print(f"\nIntegrated dataset saved to: {output_path}")

    return integrated


def analyse_relationships(df):
    """Investigate weather and electricity relationships."""

    columns = [
        "demand_mw",
        "temperature_c",
        "humidity_pct",
        "wind_speed_kmh",
        "solar_previous_hour_wm2",
        "price_aud_mwh"
    ]

    print("\nCORRELATION MATRIX")

    print(
        df[columns]
        .corr()
        .round(4)
        .to_string()
    )

    print("\nINTEGRATED DATASET PREVIEW")

    preview_columns = [
        "hour_start_aest",
        "demand_mw",
        "temperature_c",
        "humidity_pct",
        "wind_speed_kmh"
    ]

    print(
        df[preview_columns]
        .head()
        .to_string(index=False)
    )


def plot_temperature_demand(df):
    """Visualise the temperature-demand relationship."""

    CHART_DIR.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(12, 6))

    # Each point represents one hourly observation.

    ax.scatter(
        df["temperature_c"],
        df["demand_mw"],
        alpha=0.07,
        s=9,
        color="#4D7EA8",
        label="Hourly observations",
        rasterized=True
    )

    # Calculate average demand in one-degree temperature bins.

    binned = df.assign(
        temperature_bin=df["temperature_c"].round()
    ).groupby("temperature_bin").agg(
        average_demand=("demand_mw", "mean"),
        observations=("demand_mw", "size")
    ).reset_index()

    # Avoid displaying unstable averages from very small groups.

    binned = binned[binned["observations"] >= 30]

    ax.plot(
        binned["temperature_bin"],
        binned["average_demand"],
        color="#E69F43",
        linewidth=3,
        marker="o",
        markersize=4,
        label="Average demand by temperature"
    )

    ax.set_title(
        "Temperature and Victorian Electricity Demand",
        fontsize=17,
        fontweight="bold"
    )

    ax.set_xlabel("Melbourne temperature (°C)")
    ax.set_ylabel("Hourly electricity demand (MW)")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend()

    fig.text(
        0.01,
        0.015,
        "Sources: AEMO and Open-Meteo ERA5 | "
        "VIC1 | 2022–2025 | Energy Demand Intelligence",
        fontsize=9,
        color="#64748B"
    )

    fig.tight_layout(rect=(0, 0.045, 1, 1))

    chart_path = CHART_DIR / "07_temperature_demand.png"

    fig.savefig(
        chart_path,
        dpi=200,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"\n[SAVED] {chart_path.name}")

    print("\nAVERAGE DEMAND BY TEMPERATURE")

    print(
        binned.round(2)
        .to_string(index=False)
    )


def main():

    print("=" * 65)
    print("ENERGY DEMAND INTELLIGENCE")
    print("ELECTRICITY AND WEATHER DATA INTEGRATION")
    print("=" * 65)

    df = integrate_data()

    analyse_relationships(df)

    plot_temperature_demand(df)

    print("\n" + "=" * 65)
    print("DATA INTEGRATION COMPLETE")
    print("=" * 65)

    print(f"Total observations: {len(df):,}")
    print(f"Total columns:      {len(df.columns)}")
    print(f"Missing values:     {df.isna().sum().sum()}")
    print(f"First timestamp:    {df['hour_start_aest'].min()}")
    print(f"Last timestamp:     {df['hour_start_aest'].max()}")


if __name__ == "__main__":
    main()
