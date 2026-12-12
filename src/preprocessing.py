
import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "Demand (MW)",
    "demand_lag_1",
    "demand_lag_24",
    "demand_lag_168",
    "demand_roll_mean_24",
    "demand_roll_mean_168",
    "horizon",
    "target_hour_sin",
    "target_hour_cos",
    "target_dayofweek_sin",
    "target_dayofweek_cos",
    "target_month_sin",
    "target_month_cos",
    "target_lag_24"
]


def prepare_forecast_features(data):
    """
    Prepare 24 hourly forecast inputs using the latest
    available historical observation as the forecast origin.

    Returns:
        features: DataFrame containing the 14 model features.
        future_timestamps: Timestamps for the next 24 hours.
    """

    df = data.copy()

    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df = df.sort_values("Timestamp").set_index("Timestamp")

    if df.index.has_duplicates:
        raise ValueError("Duplicate timestamps found in historical data.")

    if not (df.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError("Historical data must have continuous hourly intervals.")

    demand = df["Demand (MW)"].astype(float)

    if demand.isna().any():
        raise ValueError("Demand data contains missing values.")

    if len(demand) < 169:
        raise ValueError("At least 169 hourly observations are required.")

    # Latest available forecast origin
    origin = demand.index[-1]

    # Historical features available at the forecast origin
    current_demand = demand.iloc[-1]
    lag_1 = demand.iloc[-2]
    lag_24 = demand.iloc[-25]
    lag_168 = demand.iloc[-169]

    roll_mean_24 = demand.iloc[-25:-1].mean()
    roll_mean_168 = demand.iloc[-169:-1].mean()

    # Generate the next 24 hourly timestamps
    horizons = np.arange(1, 25)
    future_timestamps = pd.date_range(
        start=origin + pd.Timedelta(hours=1),
        periods=24,
        freq="h"
    )

    # Calendar features for each target timestamp
    future_time = future_timestamps

    features = pd.DataFrame({
        "Demand (MW)": current_demand,
        "demand_lag_1": lag_1,
        "demand_lag_24": lag_24,
        "demand_lag_168": lag_168,
        "demand_roll_mean_24": roll_mean_24,
        "demand_roll_mean_168": roll_mean_168,
        "horizon": horizons,

        "target_hour_sin": np.sin(
            2 * np.pi * future_time.hour / 24
        ),
        "target_hour_cos": np.cos(
            2 * np.pi * future_time.hour / 24
        ),

        "target_dayofweek_sin": np.sin(
            2 * np.pi * future_time.day_of_week / 7
        ),
        "target_dayofweek_cos": np.cos(
            2 * np.pi * future_time.day_of_week / 7
        ),

        "target_month_sin": np.sin(
            2 * np.pi * (future_time.month - 1) / 12
        ),
        "target_month_cos": np.cos(
            2 * np.pi * (future_time.month - 1) / 12
        )
    })

    # Same-hour previous-day demand.
    # All these observations are available at the forecast origin.
    previous_day_timestamps = (
        future_timestamps - pd.Timedelta(hours=24)
    )

    features["target_lag_24"] = (
        demand.reindex(previous_day_timestamps).to_numpy()
    )

    # Preserve exact training feature order
    features = features[FEATURE_COLUMNS]

    if features.isnull().any().any():
        raise ValueError("Generated forecast features contain missing values.")

    return features, future_timestamps
