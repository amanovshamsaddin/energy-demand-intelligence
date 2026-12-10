
"""
Energy Demand Intelligence
Module: Exploratory Data Analysis

Generates business-oriented visualisations of Victorian
electricity demand and wholesale market behaviour.
"""

from pathlib import Path

import duckdb
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns


# Project configuration
BASE_DIR = Path(__file__).resolve().parents[1]
DATABASE_PATH = BASE_DIR / "data" / "processed" / "energy.duckdb"
OUTPUT_DIR = BASE_DIR / "assets" / "charts"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Visual identity
NAVY = "#16324F"
TEAL = "#168C87"
ORANGE = "#E69F43"
BLUE = "#4D7EA8"

sns.set_theme(style="whitegrid")

plt.rcParams.update({
    "figure.figsize": (12, 6),
    "figure.dpi": 120,
    "font.size": 11,
    "axes.titlesize": 17,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#CBD5E1",
    "grid.alpha": 0.25,
})


def load_data():
    """Load hourly observations from DuckDB."""

    with duckdb.connect(
        str(DATABASE_PATH),
        read_only=True
    ) as con:

        df = con.execute("""
            SELECT *
            FROM main.demand_hourly
            ORDER BY hour_start_aest
        """).df()

    df["hour_start_aest"] = pd.to_datetime(
        df["hour_start_aest"]
    )

    df["hour"] = df["hour_start_aest"].dt.hour
    df["month"] = df["hour_start_aest"].dt.month

    # Convert fixed AEST into Melbourne local time
    df["melbourne_time"] = (
        df["hour_start_aest"]
        .dt.tz_localize("Etc/GMT-10")
        .dt.tz_convert("Australia/Melbourne")
    )

    df["day_name"] = (
        df["melbourne_time"].dt.day_name()
    )

    df["local_hour"] = (
        df["melbourne_time"].dt.hour
    )

    season_map = {
        12: "Summer", 1: "Summer", 2: "Summer",
        3: "Autumn", 4: "Autumn", 5: "Autumn",
        6: "Winter", 7: "Winter", 8: "Winter",
        9: "Spring", 10: "Spring", 11: "Spring",
    }

    df["season"] = df["month"].map(season_map)

    print(f"Loaded {len(df):,} hourly observations")

    return df


def save_chart(fig, filename):
    """Export a publication-quality chart."""

    fig.text(
        0.01,
        0.015,
        "Source: AEMO | VIC1 | 2022–2025 | "
        "Energy Demand Intelligence",
        fontsize=9,
        color="#64748B"
    )

    fig.tight_layout(rect=(0, 0.045, 1, 1))

    path = OUTPUT_DIR / filename

    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"[SAVED] {filename}")


def plot_daily_demand(df):
    """Chart 1: Long-term electricity demand."""

    daily = (
        df.set_index("hour_start_aest")["demand_mw"]
        .resample("D")
        .mean()
    )

    rolling = daily.rolling(30, min_periods=30).mean()

    fig, ax = plt.subplots()

    ax.plot(
        daily.index,
        daily,
        color=BLUE,
        alpha=0.35,
        linewidth=0.8,
        label="Daily average"
    )

    ax.plot(
        rolling.index,
        rolling,
        color=NAVY,
        linewidth=2,
        label="30-day rolling average"
    )

    ax.set_title("Victorian Electricity Demand Over Time")
    ax.set_ylabel("Average demand (MW)")
    ax.set_xlabel("Year — fixed AEST")
    ax.legend()

    save_chart(fig, "01_daily_demand_trend.png")


def plot_hourly_demand(df):
    """Chart 2: Typical daily electricity demand."""

    hourly = df.groupby("hour")["demand_mw"].mean()

    fig, ax = plt.subplots()

    ax.plot(
        hourly.index,
        hourly,
        color=NAVY,
        linewidth=2.8,
        marker="o",
        markersize=4
    )

    peak_hour = hourly.idxmax()
    peak_value = hourly.max()

    ax.scatter(
        peak_hour,
        peak_value,
        color=ORANGE,
        s=100,
        zorder=5
    )

    ax.annotate(
        f"Peak: {peak_value:,.0f} MW",
        xy=(peak_hour, peak_value),
        xytext=(peak_hour - 6, peak_value - 200),
        arrowprops={"arrowstyle": "->", "color": NAVY},
        color=NAVY
    )

    ax.set_title("Average Electricity Demand by Hour")
    ax.set_xlabel("Hour of day — fixed AEST")
    ax.set_ylabel("Average demand (MW)")
    ax.set_xticks(range(24))

    save_chart(fig, "02_hourly_demand_profile.png")


def plot_seasonal_demand(df):
    """Chart 3: Seasonal average and peak demand."""

    seasonal = df.groupby("season").agg(
        average_demand=("demand_mw", "mean"),
        peak_demand=("peak_demand_mw", "max")
    )

    seasonal = seasonal.reindex([
        "Summer", "Autumn", "Winter", "Spring"
    ])

    fig, ax = plt.subplots()

    seasonal.plot(
        kind="bar",
        ax=ax,
        color=[TEAL, NAVY],
        width=0.7,
        rot=0
    )

    ax.set_title("Seasonal Electricity Demand and Peak Risk")
    ax.set_ylabel("Electricity demand (MW)")
    ax.set_xlabel("Season — fixed AEST")

    ax.legend([
        "Average hourly demand",
        "Highest five-minute demand"
    ])

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.0f",
            padding=3,
            fontsize=9
        )

    ax.set_ylim(0, seasonal.max().max() * 1.15)

    save_chart(fig, "03_seasonal_demand.png")


def plot_hourly_prices(df):
    """Chart 4: Average wholesale prices by hour."""

    hourly = (
        df.groupby("hour")["price_aud_mwh"].mean()
    )

    colors = [
        ORANGE if 17 <= hour <= 20 else BLUE
        for hour in hourly.index
    ]

    fig, ax = plt.subplots()

    ax.bar(
        hourly.index,
        hourly,
        color=colors,
        width=0.8
    )

    ax.set_title("Average Wholesale Electricity Prices")
    ax.set_xlabel("Hour of day — fixed AEST")
    ax.set_ylabel("Wholesale price (AUD/MWh)")
    ax.set_xticks(range(24))

    ax.yaxis.set_major_formatter(
        mticker.StrMethodFormatter("${x:,.0f}")
    )

    save_chart(fig, "04_hourly_wholesale_prices.png")


def plot_negative_prices(df):
    """Chart 5: Frequency of negative wholesale prices."""

    hourly = df.groupby("hour").agg(
        negative=("negative_price_intervals", "sum"),
        total=("observations", "sum")
    )

    percentage = (
        hourly["negative"] / hourly["total"] * 100
    )

    fig, ax = plt.subplots()

    ax.bar(
        percentage.index,
        percentage,
        color=TEAL,
        width=0.8
    )

    ax.set_title("Frequency of Negative Electricity Prices")
    ax.set_xlabel("Hour of day — fixed AEST")
    ax.set_ylabel("Negative five-minute intervals (%)")
    ax.set_xticks(range(24))

    ax.yaxis.set_major_formatter(
        mticker.PercentFormatter(xmax=100)
    )

    save_chart(fig, "05_negative_price_frequency.png")


def plot_weekly_heatmap(df):
    """Chart 6: Weekly electricity demand patterns."""

    day_order = [
        "Monday", "Tuesday", "Wednesday",
        "Thursday", "Friday", "Saturday", "Sunday"
    ]

    heatmap = df.pivot_table(
        index="day_name",
        columns="local_hour",
        values="demand_mw",
        aggfunc="mean"
    )

    heatmap = heatmap.reindex(
        index=day_order,
        columns=range(24)
    )

    fig, ax = plt.subplots(figsize=(15, 6))

    sns.heatmap(
        heatmap,
        cmap="YlGnBu",
        linewidths=0.2,
        ax=ax,
        cbar_kws={"label": "Average demand (MW)"}
    )

    ax.set_title("Weekly Electricity Demand Heatmap")
    ax.set_xlabel("Hour of day — Melbourne local time")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="y", rotation=0)

    save_chart(fig, "06_weekly_demand_heatmap.png")


def main():

    print("=" * 60)
    print("ENERGY DEMAND INTELLIGENCE")
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    df = load_data()

    plot_daily_demand(df)
    plot_hourly_demand(df)
    plot_seasonal_demand(df)
    plot_hourly_prices(df)
    plot_negative_prices(df)
    plot_weekly_heatmap(df)

    print("\n" + "=" * 60)
    print("EXPLORATORY DATA ANALYSIS COMPLETE")
    print("=" * 60)

    print(f"Charts generated: 6")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
