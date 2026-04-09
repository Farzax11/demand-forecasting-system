# Smart Demand Forecasting System

A full-stack data science web application that predicts product demand, recommends inventory levels, and suggests dynamic pricing — built to mimic real-world quick-commerce platforms.

---

## Live Demo

**[https://demand-forecasting-systemm.streamlit.app](https://demand-forecasting-systemm.streamlit.app)**

---

## Overview

Quick-commerce platforms live and die by how well they predict demand. This system combines machine learning, business logic, and an interactive dashboard to help optimize three core decisions:

- **How much demand to expect** — XGBoost model predicts hourly orders per city and product
- **How much stock to hold** — Inventory recommendation with a safety buffer to prevent stockouts
- **What price to charge** — Dynamic pricing that responds to demand intensity in real time

---

## Features

**Forecast Tab**
- Select city, product, date, hour, weather, and festival flag
- Get predicted demand, recommended stock, and suggested price instantly
- Color-coded alerts for demand spikes, overstock risk, and low stock
- Download a forecast report as a text file

**Trends & Analysis Tab**
- Hourly demand time series for the last 7 days
- Average demand by day of week
- Demand distribution histogram
- Heatmap of demand across every hour and day combination

**Compare Products Tab**
- Side-by-side demand comparison across multiple products
- Summary statistics table with avg, min, max, and std dev
- Downloadable comparison chart

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| Frontend | Streamlit |
| Backend API | FastAPI |
| ML Model | XGBoost |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Backend Hosting | Render |
| Frontend Hosting | Streamlit Cloud |

---

## Project Structure

```
├── backend/
│   ├── api.py                  # FastAPI REST endpoints
│   ├── model.py                # XGBoost training and prediction
│   ├── business_logic.py       # Pricing, inventory, and alert rules
│   ├── feature_engineering.py  # Lag features, rolling averages, encoding
│   ├── data_generator.py       # Simulated dataset generation
│   └── train.py                # One-time model training script
├── frontend/
│   └── app.py                  # Streamlit UI
├── requirements.txt
└── README.md
```

---

## Run Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the model (one-time, takes ~2 minutes)
python backend/train.py

# 3. Start the API — Terminal 1
uvicorn backend.api:app --port 8080

# 4. Start the frontend — Terminal 2
streamlit run frontend/app.py
```

Open `http://localhost:8501` in your browser.

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/predict` | Returns demand forecast, stock recommendation, and suggested price |
| GET | `/data` | Hourly demand records for a city-product pair |
| GET | `/cities` | List of available cities |
| GET | `/products` | List of available products |
| GET | `/compare` | Multi-product demand comparison for a city |

**Sample `/predict` request:**
```json
{
  "city": "Mumbai",
  "product": "Milk",
  "datetime_str": "2025-04-09T18:00:00",
  "is_festival": 0,
  "weather": 0,
  "current_stock": 200
}
```

---

## Dataset

Simulated 180 days of hourly demand data:

- 5 cities — Mumbai, Delhi, Bangalore, Hyderabad, Chennai
- 8 products — Milk, Bread, Eggs, Water, Chips, Juice, Rice, Noodles
- Realistic demand curves by hour of day, weekend boosts, festival spikes, and weather effects

---

## Model Details

XGBoost regressor with the following features:

- Lag features at 1, 2, 3, 6, 12, and 24 hour intervals
- Rolling demand averages over 6, 12, and 24 hour windows
- Time features: hour, day, month, day of week
- Categorical encoding for city and product
- Weekend and festival binary flags
- Weather condition (clear, rain, storm)

---

## Business Logic

| Rule | Logic |
|------|-------|
| Recommended Stock | Predicted demand + 15% safety buffer |
| Price increase | Demand > 130% of baseline — price scales up to +25% |
| Price decrease | Demand < 70% of baseline — price scales down up to -15% |
| High Demand Alert | Demand exceeds 140% of baseline |
| Overstock Risk | Current stock > 1.5x recommended stock |
| Low Stock Warning | Current stock < 80% of predicted demand |
