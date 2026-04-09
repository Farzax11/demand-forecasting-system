"""
Business logic: inventory recommendation, dynamic pricing, and alerts.
"""

from dataclasses import dataclass
from typing import Optional, List

# Base prices per product (INR)
BASE_PRICES = {
    "Milk": 60, "Bread": 40, "Eggs": 80, "Water": 20,
    "Chips": 30, "Juice": 50, "Rice": 90, "Noodles": 25,
}

# Demand thresholds for pricing decisions
HIGH_DEMAND_MULTIPLIER = 1.3   # demand > 130% of baseline → price up
LOW_DEMAND_MULTIPLIER = 0.7    # demand < 70% of baseline  → price down

SAFETY_BUFFER_PCT = 0.15       # 15% safety stock buffer
HIGH_DEMAND_ALERT_PCT = 1.4    # 40% above baseline = spike
OVERSTOCK_RISK_RATIO = 1.5     # stock > 1.5x predicted demand = overstock risk


@dataclass
class ForecastResult:
    predicted_demand: float
    recommended_stock: int
    suggested_price: float
    price_change_pct: float
    alerts: List[str]


def get_baseline(product: str, city: str = None) -> float:
    """Return the base demand for a product (used for threshold comparisons)."""
    from data_generator import BASE_DEMAND, CITY_MULTIPLIER
    base = BASE_DEMAND.get(product, 80)
    mult = CITY_MULTIPLIER.get(city, 1.0) if city else 1.0
    return base * mult


def compute_inventory(predicted_demand: float) -> int:
    """Add safety buffer to predicted demand."""
    return int(predicted_demand * (1 + SAFETY_BUFFER_PCT))


def compute_price(product: str, predicted_demand: float, baseline: float) -> tuple[float, float]:
    """
    Dynamic pricing based on demand vs baseline.
    Returns (suggested_price, price_change_pct).
    """
    base_price = BASE_PRICES.get(product, 50)
    ratio = predicted_demand / baseline if baseline > 0 else 1.0

    if ratio >= HIGH_DEMAND_MULTIPLIER:
        # Scale price increase: up to +25% at 2x demand
        pct = min(25.0, (ratio - 1) * 20)
        return round(base_price * (1 + pct / 100), 2), round(pct, 1)
    elif ratio <= LOW_DEMAND_MULTIPLIER:
        # Scale price decrease: up to -15%
        pct = min(15.0, (1 - ratio) * 20)
        return round(base_price * (1 - pct / 100), 2), round(-pct, 1)
    else:
        return float(base_price), 0.0


def generate_alerts(
    predicted_demand: float,
    baseline: float,
    recommended_stock: int,
    current_stock: Optional[int] = None,
) -> List[str]:
    alerts = []
    ratio = predicted_demand / baseline if baseline > 0 else 1.0

    if ratio >= HIGH_DEMAND_ALERT_PCT:
        alerts.append("High Demand Alert: Demand spike detected. Consider restocking immediately.")

    if current_stock is not None:
        if current_stock > recommended_stock * OVERSTOCK_RISK_RATIO:
            alerts.append("Overstock Risk: Current stock significantly exceeds predicted demand.")
        if current_stock < predicted_demand * 0.8:
            alerts.append("Low Stock Warning: Current stock may be insufficient to meet demand.")

    if ratio <= LOW_DEMAND_MULTIPLIER:
        alerts.append("Low Demand: Consider promotional pricing to clear inventory.")

    return alerts


def run_forecast(
    city: str,
    product: str,
    predicted_demand: float,
    current_stock: Optional[int] = None,
) -> ForecastResult:
    baseline = get_baseline(product, city)
    stock = compute_inventory(predicted_demand)
    price, price_pct = compute_price(product, predicted_demand, baseline)
    alerts = generate_alerts(predicted_demand, baseline, stock, current_stock)

    return ForecastResult(
        predicted_demand=predicted_demand,
        recommended_stock=stock,
        suggested_price=price,
        price_change_pct=price_pct,
        alerts=alerts,
    )
