
"""
Energy Demand Intelligence
Automated Data and Model Integrity Tests

Validates analytical datasets, historical features,
forecast outputs, performance metrics and risk logic.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"


@pytest.fixture(scope="module")
def market():
    return pd.read_parquet(
        DATA_DIR / "energy_weather_hourly.parquet"
    ).sort_values("hour_start_aest").reset_index(drop=True)


@pytest.fixture(scope="module")
def features():
    return pd.read_parquet(
        DATA_DIR / "model_features.parquet"
    ).sort_values("hour_start_aest").reset_index(drop=True)


@pytest.fixture(scope="module")
def forecasts():
    return pd.read_parquet(
        DATA_DIR / "forecast_intelligence.parquet"
    ).sort_values("hour_start_aest").reset_index(drop=True)


@pytest.fixture(scope="module")
def risk_metrics():
    return pd.read_csv(
        REPORT_DIR / "risk_metrics.csv"
    ).iloc[0]


def test_market_data_completeness(market):

    assert len(market) == 35064
    assert len(market.columns) == 14

    assert market["hour_start_aest"].min() == pd.Timestamp(
        "2022-01-01 00:00:00"
    )

    assert market["hour_start_aest"].max() == pd.Timestamp(
        "2025-12-31 23:00:00"
    )


def test_timestamp_integrity(market):

    assert not market["hour_start_aest"].duplicated().any()

    intervals = market["hour_start_aest"].diff().dropna()

    assert intervals.eq(pd.Timedelta(hours=1)).all()

    assert market["observations"].eq(12).all()


def test_market_data_quality(market):

    assert not market.isna().any().any()

    assert market["demand_mw"].gt(0).all()

    assert market["humidity_pct"].between(0, 100).all()

    assert market["wind_speed_kmh"].ge(0).all()

    assert market["solar_previous_hour_wm2"].ge(0).all()

    numeric = market.select_dtypes(include="number")

    assert np.isfinite(numeric.to_numpy()).all()


def test_historical_demand_features(market, features):

    assert len(features) == 34896

    assert not features.isna().any().any()

    historical = market.set_index(
        "hour_start_aest"
    )["demand_mw"]

    for lag in [24, 48, 168]:

        source_times = (
            features["hour_start_aest"]
            - pd.Timedelta(hours=lag)
        )

        expected = source_times.map(historical)

        np.testing.assert_allclose(
            features[f"demand_lag_{lag}h"].to_numpy(),
            expected.to_numpy()
        )

        assert (
            source_times < features["forecast_origin_aest"]
        ).all()

    assert "temperature_c" not in features.columns
    assert "price_aud_mwh" not in features.columns


def test_chronological_splits(features):

    expected_counts = {
        "train": 17352,
        "validation": 8784,
        "test": 8760
    }

    assert features["split"].value_counts().to_dict() == (
        expected_counts
    )

    train = features[features["split"] == "train"]
    validation = features[features["split"] == "validation"]
    test = features[features["split"] == "test"]

    assert (
        train["hour_start_aest"].max()
        < validation["hour_start_aest"].min()
    )

    assert (
        validation["hour_start_aest"].max()
        < test["hour_start_aest"].min()
    )


def test_forecast_completeness(forecasts):

    assert len(forecasts) == 8760

    assert not forecasts["hour_start_aest"].duplicated().any()

    daily_counts = forecasts.groupby(
        "forecast_origin_aest"
    ).size()

    assert len(daily_counts) == 365
    assert daily_counts.eq(24).all()

    assert forecasts["predicted_demand_mw"].gt(0).all()

    assert np.isfinite(
        forecasts["predicted_demand_mw"].to_numpy()
    ).all()

    expected_horizon = (
        forecasts["hour_start_aest"]
        - forecasts["forecast_origin_aest"]
    ).dt.total_seconds() / 3600 + 1

    np.testing.assert_allclose(
        forecasts["forecast_horizon_hours"],
        expected_horizon
    )


def test_reported_model_performance(forecasts):

    metrics = pd.read_csv(
        REPORT_DIR / "test_metrics.csv"
    )

    model_name = forecasts["model"].iloc[0]

    selected = metrics.loc[
        metrics["model"] == model_name
    ].iloc[0]

    actual = forecasts["actual_demand_mw"]
    predicted = forecasts["predicted_demand_mw"]

    errors = actual - predicted

    mae = errors.abs().mean()

    rmse = np.sqrt((errors ** 2).mean())

    mape = (
        errors.abs() / actual
    ).mean() * 100

    assert mae == pytest.approx(selected["mae_mw"])
    assert rmse == pytest.approx(selected["rmse_mw"])
    assert mape == pytest.approx(selected["mape_pct"])

    np.testing.assert_allclose(
        forecasts["absolute_error_mw"],
        errors.abs()
    )


def test_risk_classification(forecasts, risk_metrics):

    threshold = risk_metrics["high_demand_threshold_mw"]

    expected = np.select(
        [
            forecasts["predicted_demand_mw"] >= threshold,
            forecasts["upper_bound_mw"] >= threshold
        ],
        [
            "HIGH",
            "ELEVATED"
        ],
        default="NORMAL"
    )

    np.testing.assert_array_equal(
        forecasts["risk_level"].to_numpy(),
        expected
    )

    assert set(forecasts["risk_level"]) == {
        "NORMAL", "ELEVATED", "HIGH"
    }

    actual = forecasts["actual_demand_mw"] >= threshold
    flagged = forecasts["risk_level"].eq("HIGH")

    assert int((actual & flagged).sum()) == (
        risk_metrics["true_positives"]
    )

    assert int((actual & ~flagged).sum()) == (
        risk_metrics["false_negatives"]
    )


def test_prediction_intervals(forecasts, risk_metrics):

    assert (
        forecasts["lower_bound_mw"]
        <= forecasts["predicted_demand_mw"]
    ).all()

    assert (
        forecasts["upper_bound_mw"]
        >= forecasts["predicted_demand_mw"]
    ).all()

    assert forecasts["lower_bound_mw"].ge(0).all()

    covered = forecasts["actual_demand_mw"].between(
        forecasts["lower_bound_mw"],
        forecasts["upper_bound_mw"]
    )

    coverage = covered.mean() * 100

    assert coverage == pytest.approx(
        risk_metrics["interval_coverage_pct"]
    )


def test_feature_importance():

    importance = pd.read_csv(
        REPORT_DIR / "feature_importance.csv"
    )

    assert len(importance) == 15

    assert not importance["feature"].duplicated().any()

    assert importance["importance_std_mw"].ge(0).all()

    assert np.isfinite(
        importance["importance_mean_mw"].to_numpy()
    ).all()
