"""
FastAPI backend exposing /predict and /data endpoints.
Run with: uvicorn api:app --reload --port 8000
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import pandas as pd
import traceback
from datetime import datetime

from model import predict_demand
from business_logic import run_forecast
from data_generator import generate_dataset, CITIES, PRODUCTS

app = FastAPI(title="Smart Demand Forecasting API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cache sample dataset in memory
_sample_df: Optional[pd.DataFrame] = None


def get_sample_df() -> pd.DataFrame:
    global _sample_df
    if _sample_df is None:
        _sample_df = generate_dataset(days=30)
    return _sample_df


# ── Request / Response models ──────────────────────────────────────────────────

class PredictRequest(BaseModel):
    city: str
    product: str
    datetime_str: str          # ISO format: "2025-03-14T18:00:00"
    is_festival: int = 0
    weather: int = 0           # 0=clear, 1=rain, 2=storm
    current_stock: Optional[int] = None


class PredictResponse(BaseModel):
    city: str
    product: str
    datetime_str: str
    predicted_demand: float
    recommended_stock: int
    suggested_price: float
    price_change_pct: float
    alerts: List[str]


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"message": "Smart Demand Forecasting API is running."}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    try:
        dt = pd.Timestamp(req.datetime_str)

        df = get_sample_df()
        history = (
            df[(df["city"] == req.city) & (df["product"] == req.product)]
            .sort_values("datetime")["demand"]
            .tail(24)
            .tolist()
        )

        predicted = predict_demand(
            city=req.city,
            product=req.product,
            dt=dt,
            is_festival=req.is_festival,
            weather=req.weather,
            recent_demands=history,
        )

        result = run_forecast(
            city=req.city,
            product=req.product,
            predicted_demand=predicted,
            current_stock=req.current_stock,
        )

        return PredictResponse(
            city=req.city,
            product=req.product,
            datetime_str=req.datetime_str,
            predicted_demand=result.predicted_demand,
            recommended_stock=result.recommended_stock,
            suggested_price=result.suggested_price,
            price_change_pct=result.price_change_pct,
            alerts=result.alerts,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}")


@app.get("/data")
def get_data(
    city: str = Query(default="Mumbai"),
    product: str = Query(default="Milk"),
    limit: int = Query(default=168, le=1000),
):
    """Returns recent hourly demand records for a city-product pair."""
    df = get_sample_df()
    filtered = (
        df[(df["city"] == city) & (df["product"] == product)]
        .sort_values("datetime")
        .tail(limit)
    )
    return filtered[["datetime", "city", "product", "demand", "is_weekend", "is_festival", "weather"]].to_dict(orient="records")


@app.get("/cities")
def get_cities():
    return {"cities": CITIES}


@app.get("/products")
def get_products():
    return {"products": PRODUCTS}


@app.get("/compare")
def compare(
    city: str = Query(default="Mumbai"),
    products: str = Query(default="Milk,Bread,Eggs"),
    days: int = Query(default=7),
):
    """Compare demand across multiple products for a city."""
    df = get_sample_df()
    product_list = [p.strip() for p in products.split(",")]
    filtered = df[
        (df["city"] == city) &
        (df["product"].isin(product_list))
    ].sort_values("datetime").groupby("product").tail(days * 24)

    return filtered[["datetime", "product", "demand"]].to_dict(orient="records")
