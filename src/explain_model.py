"""Recreate the validation model and measure held-out permutation importance.

Run from the project root: python src/explain_model.py
Does not modify the deployed model or tune on the 2025 test set.
"""
from pathlib import Path

import pandas as pd
from sklearn.inspection import permutation_importance

from feature_engineering import FEATURE_COLUMNS, TARGET
from train_models import create_models

ROOT = Path(__file__).resolve().parents[1]


def main():
    data = pd.read_parquet(ROOT / "data/processed/model_features.parquet")
    train = data.loc[data["split"].eq("train")]
    validation = data.loc[data["split"].eq("validation")]
    if len(train) != 17352 or len(validation) != 8784:
        raise ValueError("Unexpected chronological split sizes")
    name = pd.read_csv(ROOT / "reports/validation_metrics.csv").sort_values("mae_mw").iloc[0]["model"]
    models = create_models()
    if name not in models:
        raise ValueError("Permutation importance requires a fitted ML model, not a naive benchmark")
    model = models[name]
    print(f"Recreating {name} using {len(train):,} training rows...")
    model.fit(train[FEATURE_COLUMNS], train[TARGET])
    print(f"Calculating permutation importance on {len(validation):,} validation rows...", flush=True)
    result = permutation_importance(model, validation[FEATURE_COLUMNS], validation[TARGET],
                                    scoring="neg_mean_absolute_error", n_repeats=5,
                                    random_state=42, n_jobs=1)
    report = pd.DataFrame({"feature": FEATURE_COLUMNS,
                           "importance_mean_mw": result.importances_mean,
                           "importance_std_mw": result.importances_std,
                           "model": name}).sort_values("importance_mean_mw", ascending=False)
    path = ROOT / "reports/feature_importance.csv"
    report.to_csv(path, index=False)
    print(report.round(3).to_string(index=False))
    print(f"FEATURE IMPORTANCE COMPLETE\nSaved to: {path}")


if __name__ == "__main__":
    main()
