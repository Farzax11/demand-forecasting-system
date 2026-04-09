"""
Feature engineering: extracts time features, encodes categoricals,
creates lag features and rolling averages.
"""

import pandas as pd
import numpy as np


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"])

    # --- Time features ---
    df["hour"] = df["datetime"].dt.hour
    df["day"] = df["datetime"].dt.day
    df["month"] = df["datetime"].dt.month
    df["day_of_week"] = df["datetime"].dt.dayofweek

    # --- Categorical encoding ---
    df["city_code"] = df["city"].astype("category").cat.codes
    df["product_code"] = df["product"].astype("category").cat.codes

    # --- Lag features (per city-product group) ---
    group_cols = ["city", "product"]
    df.sort_values(group_cols + ["datetime"], inplace=True)

    for lag in [1, 2, 3, 6, 12, 24]:
        df[f"lag_{lag}"] = df.groupby(group_cols)["demand"].shift(lag)

    # --- Rolling averages ---
    for window in [6, 12, 24]:
        df[f"rolling_mean_{window}"] = (
            df.groupby(group_cols)["demand"]
            .transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
        )

    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


FEATURE_COLS = [
    "hour", "day", "month", "day_of_week",
    "is_weekend", "is_festival", "weather",
    "city_code", "product_code",
    "lag_1", "lag_2", "lag_3", "lag_6", "lag_12", "lag_24",
    "rolling_mean_6", "rolling_mean_12", "rolling_mean_24",
]
