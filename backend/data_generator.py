"""
Generates a realistic simulated demand dataset for quick-commerce platforms.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

CITIES = ["Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai"]
PRODUCTS = ["Milk", "Bread", "Eggs", "Water", "Chips", "Juice", "Rice", "Noodles"]

# Festival dates (binary flag)
FESTIVAL_DATES = {
    "2024-10-12", "2024-10-13", "2024-11-01", "2024-11-15",
    "2024-12-25", "2025-01-01", "2025-01-14", "2025-03-14",
}

# Base demand per product
BASE_DEMAND = {
    "Milk": 120, "Bread": 100, "Eggs": 90, "Water": 80,
    "Chips": 60, "Juice": 70, "Rice": 110, "Noodles": 85,
}

# City demand multiplier
CITY_MULTIPLIER = {
    "Mumbai": 1.3, "Delhi": 1.2, "Bangalore": 1.1,
    "Hyderabad": 1.0, "Chennai": 0.95,
}


def generate_dataset(days: int = 180) -> pd.DataFrame:
    """Generate hourly demand data for all city-product combinations."""
    np.random.seed(42)
    records = []

    start_date = datetime(2024, 7, 1)

    for day_offset in range(days):
        current_date = start_date + timedelta(days=day_offset)
        date_str = current_date.strftime("%Y-%m-%d")
        is_festival = 1 if date_str in FESTIVAL_DATES else 0
        is_weekend = 1 if current_date.weekday() >= 5 else 0
        day_of_week = current_date.weekday()

        for hour in range(24):
            dt = current_date + timedelta(hours=hour)

            # Hour-of-day demand curve (peak at 8am, 1pm, 7pm)
            hour_factor = (
                1.5 if hour in [7, 8, 9] else
                1.3 if hour in [12, 13, 14] else
                1.4 if hour in [18, 19, 20] else
                0.4 if hour in [0, 1, 2, 3, 4] else
                0.8
            )

            for city in CITIES:
                for product in PRODUCTS:
                    base = BASE_DEMAND[product] * CITY_MULTIPLIER[city]

                    # Compose demand with noise
                    demand = (
                        base
                        * hour_factor
                        * (1.2 if is_weekend else 1.0)
                        * (1.35 if is_festival else 1.0)
                        + np.random.normal(0, base * 0.1)
                    )
                    demand = max(0, round(demand))

                    # Simulated weather: 0=clear, 1=rain, 2=storm
                    weather = np.random.choice([0, 1, 2], p=[0.7, 0.2, 0.1])

                    records.append({
                        "datetime": dt,
                        "city": city,
                        "product": product,
                        "demand": demand,
                        "day_of_week": day_of_week,
                        "is_weekend": is_weekend,
                        "is_festival": is_festival,
                        "weather": weather,
                    })

    df = pd.DataFrame(records)
    df.sort_values(["city", "product", "datetime"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


if __name__ == "__main__":
    df = generate_dataset()
    df.to_csv("dataset.csv", index=False)
    print(f"Dataset generated: {df.shape[0]} rows")
    print(df.head())
