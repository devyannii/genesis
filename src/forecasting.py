
from pathlib import Path

import joblib
import pandas as pd


# Locate the saved model artifacts
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "genesis_model.joblib"


def load_artifacts():
    """Load trained quantile models and calibration settings."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"GENESIS model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def predict_demand(features, artifacts=None):
    """
    Generate P10, P50 and P90 demand forecasts.

    Parameters
    ----------
    features : pandas.DataFrame
        Input features containing the 14 training columns.
    artifacts : dict, optional
        Loaded GENESIS model artifacts.

    Returns
    -------
    pandas.DataFrame
        Calibrated prediction intervals and median forecasts.
    """

    if artifacts is None:
        artifacts = load_artifacts()

    feature_columns = artifacts["feature_columns"]
    quantile_models = artifacts["quantile_models"]
    corrections = artifacts["horizon_corrections"]

    # Validate required columns
    missing = [
        col for col in feature_columns
        if col not in features.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required features: {missing}"
        )

    # Preserve the exact training feature order
    X = features[feature_columns].copy()

    if X.isnull().any().any():
        raise ValueError("Input features contain missing values.")

    # Generate quantile predictions
    p10 = quantile_models[0.1].predict(X)
    p50 = quantile_models[0.5].predict(X)
    p90 = quantile_models[0.9].predict(X)

    # Apply horizon-specific conformal corrections
    horizons = X["horizon"].to_numpy()

    calibrated_lower = p10.copy()
    calibrated_upper = p90.copy()

    for horizon, correction in corrections.items():
        mask = horizons == int(horizon)

        calibrated_lower[mask] -= correction
        calibrated_upper[mask] += correction

    results = pd.DataFrame({
        "Horizon": horizons,
        "P10": calibrated_lower,
        "P50": p50,
        "P90": calibrated_upper
    }, index=features.index)

    return results
