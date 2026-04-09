# Smart Demand Forecasting System

End-to-end demand forecasting, inventory optimization, and dynamic pricing for quick-commerce platforms.

## Stack
- **Backend**: FastAPI + XGBoost + Pandas/NumPy
- **Frontend**: Streamlit
- **Data**: Simulated realistic hourly demand (5 cities × 8 products × 180 days)

## Setup

```bash
cd smart-demand-forecasting
pip install -r requirements.txt
```

## Run

### Step 1 — Train the model (one-time)
```bash
python backend/train.py
```

### Step 2 — Start the API
```bash
uvicorn backend.api:app --reload --port 8000
```

### Step 3 — Start the frontend (new terminal)
```bash
streamlit run frontend/app.py
```

Open http://localhost:8501 in your browser.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/predict` | Get demand forecast + inventory + price |
| GET | `/data` | Sample dataset for a city-product pair |
| GET | `/cities` | List of available cities |
| GET | `/products` | List of available products |
| GET | `/compare` | Multi-product demand comparison |

### Example `/predict` request
```json
{
  "city": "Mumbai",
  "product": "Milk",
  "datetime_str": "2025-03-14T18:00:00",
  "is_festival": 0,
  "weather": 0,
  "current_stock": 200
}
```

## Features
- XGBoost model with lag features, rolling averages, time features
- Dynamic pricing: demand spikes → price up, low demand → price down
- Inventory recommendation with 15% safety buffer
- Alerts: High Demand, Low Stock, Overstock Risk
- Downloadable forecast reports and charts
- Multi-product comparison dashboard
