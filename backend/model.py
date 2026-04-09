"""
Trains an XGBoost model on the engineered dataset and saves it.
Also provides a predict() helper used by the API.
"""

import os
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

from data_generator import generate_dataset, CITIES, PRODUCTS
from feature_engineering import engineer_features, FEATURE_COLS

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.joblib")
CITY_CATS = CITIES
PRODUCT_CATS = PRODUCTS


def train():
    print("Generating dataset...")
    df = generate_dataset(days=180)

    print("Engineering features...")
    df = engineer_features(df)

    X = df[FEATURE_COLS]
    y = df["demand"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Training XGBoost model...")
    model = XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    print(f"Test MAE: {mae:.2f}")

    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")
    return model


def load_model():
    if not os.path.exists(MODEL_PATH):
        print("Model not found, training now...")
        return train()
    return joblib.load(MODEL_PATH)


def predict_demand(
    city: str,
    product: str,
    dt: pd.Timestamp,
    is_festival: int = 0,
    weather: int = 0,
    recent_demands: list = None,
) -> float:
    """
    Predict demand for a single city-product-datetime combination.
    recent_demands: list of last 24 hourly demand values (newest last).
    """
    model = load_model()

    if recent_demands is None or len(recent_demands) < 24:
        # Use base demand as fallback
        from data_generator import BASE_DEMAND, CITY_MULTIPLIER
        base = BASE_DEMAND.get(product, 80) * CITY_MULTIPLIER.get(city, 1.0)
        recent_demands = [base] * 24

    rd = list(recent_demands)
    while len(rd) < 24:
        rd.insert(0, rd[0])

    is_weekend = 1 if dt.dayofweek >= 5 else 0
    city_code = CITY_CATS.index(city) if city in CITY_CATS else 0
    product_code = PRODUCT_CATS.index(product) if product in PRODUCT_CATS else 0

    rolling_6 = float(np.mean(rd[-6:]))
    rolling_12 = float(np.mean(rd[-12:]))
    rolling_24 = float(np.mean(rd[-24:]))

    features = {
        "hour": dt.hour,
        "day": dt.day,
        "month": dt.month,
        "day_of_week": dt.dayofweek,
        "is_weekend": is_weekend,
        "is_festival": is_festival,
        "weather": weather,
        "city_code": city_code,
        "product_code": product_code,
        "lag_1": rd[-1],
        "lag_2": rd[-2],
        "lag_3": rd[-3],
        "lag_6": rd[-6],
        "lag_12": rd[-12],
        "lag_24": rd[-24],
        "rolling_mean_6": rolling_6,
        "rolling_mean_12": rolling_12,
        "rolling_mean_24": rolling_24,
    }

    X = pd.DataFrame([features])[FEATURE_COLS]
    pred = float(model.predict(X)[0])
    return max(0.0, round(pred, 2))


if __name__ == "__main__":
    train()
