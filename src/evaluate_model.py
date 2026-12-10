
"""
Energy Demand Intelligence
Module: Advanced Model Evaluation and Risk Intelligence

Evaluates forecast errors, empirical uncertainty,
and high-demand alerts using historical backtesting.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"
CHART_DIR = BASE_DIR / "assets" / "charts"

NAVY = "#16324F"
TEAL = "#168C87"
ORANGE = "#E69F43"
BLUE = "#4D7EA8"

sns.set_theme(style="whitegrid")

plt.rcParams.update({
    "figure.figsize": (12, 6),
    "axes.titlesize": 17,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.alpha": 0.25
})


def load_data():
    """Load historical forecasts and performance metrics."""

    validation = pd.read_parquet(
        DATA_DIR / "validation_predictions.parquet"
    )

    test = pd.read_parquet(
        DATA_DIR / "test_predictions.parquet"
    )

    features = pd.read_parquet(
        DATA_DIR / "model_features.parquet"
    )

    leaderboard = pd.read_csv(
        REPORT_DIR / "validation_metrics.csv"
    )

    if len(validation) != 8784 or len(test) != 8760:
        raise ValueError("Unexpected prediction dataset size")

    print(f"Validation predictions: {len(validation):,}")
    print(f"Test predictions:       {len(test):,}")

    return validation, test, features, leaderboard


def add_uncertainty(validation, test):
    """
    Estimate approximate prediction intervals from
    validation residuals at each forecast horizon.

    These are empirical estimates, not guaranteed intervals.
    """

    validation = validation.copy()

    validation["absolute_error_mw"] = (
        validation["actual_demand_mw"]
        - validation["predicted_demand_mw"]
    ).abs()

    uncertainty = (
        validation.groupby("forecast_horizon_hours")
        ["absolute_error_mw"]
        .quantile(0.90)
        .rename("uncertainty_mw")
        .reset_index()
    )

    test = test.merge(
        uncertainty,
        on="forecast_horizon_hours",
        how="left",
        validate="many_to_one"
    )

    if test["uncertainty_mw"].isna().any():
        raise ValueError("Missing uncertainty estimates")

    test["lower_bound_mw"] = (
        test["predicted_demand_mw"]
        - test["uncertainty_mw"]
    ).clip(lower=0)

    test["upper_bound_mw"] = (
        test["predicted_demand_mw"]
        + test["uncertainty_mw"]
    )

    test["within_interval"] = (
        test["actual_demand_mw"].between(
            test["lower_bound_mw"],
            test["upper_bound_mw"]
        )
    )

    coverage = test["within_interval"].mean() * 100

    print("\nFORECAST UNCERTAINTY")
    print("Nominal interval coverage: 90%")
    print(f"Actual test coverage: {coverage:.2f}%")

    return test


def add_risk_alerts(test, features):
    """Identify high-demand periods using pre-test data."""

    historical = features[
        features["split"].isin(["train", "validation"])
    ]

    threshold = historical["demand_mw"].quantile(0.95)

    test["risk_level"] = np.select(
        [
            test["predicted_demand_mw"] >= threshold,
            test["upper_bound_mw"] >= threshold
        ],
        [
            "HIGH",
            "ELEVATED"
        ],
        default="NORMAL"
    )

    test["actual_high_demand"] = (
        test["actual_demand_mw"] >= threshold
    )

    test["predicted_high_demand"] = (
        test["predicted_demand_mw"] >= threshold
    )

    print("\nPEAK DEMAND RISK ANALYSIS")
    print(f"High-demand threshold: {threshold:,.2f} MW")

    print("\nALERT DISTRIBUTION")
    print(test["risk_level"].value_counts().to_string())

    return test, threshold


def evaluate_risk(test, threshold):
    """Measure high-demand detection performance."""

    actual = test["actual_high_demand"]
    predicted = test["predicted_high_demand"]

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[False, True]
    ).ravel()

    summary = {
        "high_demand_threshold_mw": threshold,

        "actual_high_demand_hours": int(actual.sum()),

        "predicted_high_demand_hours": int(predicted.sum()),

        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),

        "precision_pct": precision_score(
            actual, predicted, zero_division=0
        ) * 100,

        "recall_pct": recall_score(
            actual, predicted, zero_division=0
        ) * 100,

        "f1_score": f1_score(
            actual, predicted, zero_division=0
        ),

        "interval_coverage_pct": (
            test["within_interval"].mean() * 100
        ),

        "mean_interval_width_mw": (
            test["upper_bound_mw"]
            - test["lower_bound_mw"]
        ).mean()
    }

    print("\nHIGH-DEMAND DETECTION PERFORMANCE")

    for key, value in summary.items():
        print(f"{key:35s}: {value:,.2f}")

    pd.DataFrame([summary]).to_csv(
        REPORT_DIR / "risk_metrics.csv",
        index=False
    )


def evaluate_horizons(test):
    """Evaluate accuracy across all 24 forecast horizons."""

    horizon = test.groupby(
        "forecast_horizon_hours",
        as_index=False
    ).agg(
        mae_mw=("absolute_error_mw", "mean"),
        mean_error_mw=("error_mw", "mean"),
        interval_coverage=("within_interval", "mean"),
        observations=("actual_demand_mw", "size")
    )

    horizon["interval_coverage_pct"] = (
        horizon.pop("interval_coverage") * 100
    )

    horizon.to_csv(
        REPORT_DIR / "horizon_metrics.csv",
        index=False
    )

    print("\nPERFORMANCE BY FORECAST HORIZON")
    print(horizon.round(2).to_string(index=False))

    return horizon


def save_chart(fig, filename):

    fig.text(
        0.01,
        0.015,
        "Source: AEMO | Energy Demand Intelligence | "
        "Historical forecasting evaluation",
        fontsize=9,
        color="#64748B"
    )

    fig.tight_layout(rect=(0, 0.045, 1, 1))

    fig.savefig(
        CHART_DIR / filename,
        dpi=200,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"[SAVED] {filename}")


def plot_leaderboard(leaderboard):

    ordered = leaderboard.sort_values(
        "mae_mw",
        ascending=False
    )

    colors = [
        TEAL if name == "Random Forest" else BLUE
        for name in ordered["model"]
    ]

    fig, ax = plt.subplots()

    bars = ax.barh(
        ordered["model"],
        ordered["mae_mw"],
        color=colors
    )

    ax.bar_label(
        bars,
        fmt="%.1f MW",
        padding=5
    )

    ax.set_xlim(0, ordered["mae_mw"].max() * 1.22)

    ax.set_title("Forecasting Model Comparison — 2024")
    ax.set_xlabel("Mean absolute error (MW)")

    save_chart(fig, "08_model_comparison.png")


def plot_forecast_week(test, threshold):
    """Display a fixed seven-day test-period example."""

    week = test[
        (test["hour_start_aest"] >= "2025-07-14")
        &
        (test["hour_start_aest"] < "2025-07-21")
    ]

    fig, ax = plt.subplots(figsize=(15, 6))

    ax.fill_between(
        week["hour_start_aest"],
        week["lower_bound_mw"],
        week["upper_bound_mw"],
        color=BLUE,
        alpha=0.16,
        label="Approximate 90% prediction interval"
    )

    ax.plot(
        week["hour_start_aest"],
        week["actual_demand_mw"],
        color=NAVY,
        linewidth=2,
        label="Actual demand"
    )

    ax.plot(
        week["hour_start_aest"],
        week["predicted_demand_mw"],
        color=ORANGE,
        linewidth=2,
        linestyle="--",
        label="Random Forest forecast"
    )

    ax.axhline(
        threshold,
        color="#B45309",
        linestyle=":",
        label="High-demand threshold"
    )

    ax.set_title("Victorian Electricity Demand Forecast")
    ax.set_ylabel("Electricity demand (MW)")
    ax.set_xlabel("14–20 July 2025 — fixed AEST")

    ax.legend(loc="best")

    save_chart(fig, "09_actual_vs_forecast.png")


def plot_horizon_errors(horizon):

    fig, ax = plt.subplots()

    ax.plot(
        horizon["forecast_horizon_hours"],
        horizon["mae_mw"],
        color=NAVY,
        linewidth=2.5,
        marker="o",
        markersize=4
    )

    ax.set_title("Forecast Accuracy by Prediction Horizon")
    ax.set_xlabel("Hours ahead")
    ax.set_ylabel("Mean absolute error (MW)")
    ax.set_xticks(range(1, 25))

    save_chart(fig, "10_forecast_horizon_error.png")


def plot_daily_peaks(test):

    daily = test.groupby(
        "forecast_origin_aest"
    ).agg(
        actual_peak=("actual_demand_mw", "max"),
        predicted_peak=("predicted_demand_mw", "max")
    )

    fig, ax = plt.subplots(figsize=(8, 8))

    ax.scatter(
        daily["actual_peak"],
        daily["predicted_peak"],
        color=TEAL,
        alpha=0.5,
        s=30
    )

    lower = daily.min().min()
    upper = daily.max().max()

    ax.plot(
        [lower, upper],
        [lower, upper],
        color=NAVY,
        linestyle="--",
        label="Perfect forecast"
    )

    ax.set_xlim(lower - 100, upper + 100)
    ax.set_ylim(lower - 100, upper + 100)
    ax.set_aspect("equal", adjustable="box")

    ax.set_title("Daily Peak Demand Forecast Accuracy")
    ax.set_xlabel("Actual daily peak hourly demand (MW)")
    ax.set_ylabel("Predicted daily peak hourly demand (MW)")
    ax.legend()

    save_chart(fig, "11_daily_peak_accuracy.png")


def main():

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("ENERGY DEMAND INTELLIGENCE")
    print("ADVANCED MODEL EVALUATION AND RISK INTELLIGENCE")
    print("=" * 65)

    validation, test, features, leaderboard = load_data()

    test = add_uncertainty(validation, test)

    test, threshold = add_risk_alerts(test, features)

    evaluate_risk(test, threshold)

    horizon = evaluate_horizons(test)

    print("\nGENERATING EVALUATION CHARTS")

    plot_leaderboard(leaderboard)
    plot_forecast_week(test, threshold)
    plot_horizon_errors(horizon)
    plot_daily_peaks(test)

    output_path = DATA_DIR / "forecast_intelligence.parquet"

    test.to_parquet(
        output_path,
        index=False
    )

    print("\n" + "=" * 65)
    print("MODEL EVALUATION COMPLETE")
    print("=" * 65)

    print(f"Forecast observations: {len(test):,}")
    print(f"Forecast days: 365")
    print(f"Evaluation charts generated: 4")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
