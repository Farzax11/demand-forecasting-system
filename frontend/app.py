"""
Streamlit frontend for Smart Demand Forecasting System.
Run with: streamlit run frontend/app.py
"""

import streamlit as st
import requests
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import io
from datetime import datetime, date, time

API_BASE = "https://demand-forecasting-system-zjg4.onrender.com"

st.set_page_config(
    page_title="Smart Demand Forecasting",
    page_icon=None,
    layout="wide",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.main-title {
    font-size: 2rem;
    font-weight: 700;
    color: #1a1a2e;
    letter-spacing: -0.5px;
    margin-bottom: 0;
}

.sub-caption {
    font-size: 0.85rem;
    color: #6b7280;
    margin-top: 2px;
    margin-bottom: 1.5rem;
    letter-spacing: 0.3px;
}

.metric-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 1.2rem 1.5rem;
    text-align: center;
}

.metric-label {
    font-size: 0.75rem;
    font-weight: 600;
    color: #6b7280;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    margin-bottom: 0.4rem;
}

.metric-value {
    font-size: 1.9rem;
    font-weight: 700;
    color: #1a1a2e;
    line-height: 1.1;
}

.metric-delta-pos {
    font-size: 0.8rem;
    color: #16a34a;
    font-weight: 500;
    margin-top: 0.2rem;
}

.metric-delta-neg {
    font-size: 0.8rem;
    color: #dc2626;
    font-weight: 500;
    margin-top: 0.2rem;
}

.metric-delta-neutral {
    font-size: 0.8rem;
    color: #6b7280;
    font-weight: 500;
    margin-top: 0.2rem;
}

.alert-high {
    background: #fef2f2;
    border-left: 4px solid #dc2626;
    border-radius: 6px;
    padding: 0.75rem 1rem;
    color: #991b1b;
    font-size: 0.875rem;
    margin-bottom: 0.5rem;
}

.alert-warn {
    background: #fffbeb;
    border-left: 4px solid #f59e0b;
    border-radius: 6px;
    padding: 0.75rem 1rem;
    color: #92400e;
    font-size: 0.875rem;
    margin-bottom: 0.5rem;
}

.alert-info {
    background: #eff6ff;
    border-left: 4px solid #3b82f6;
    border-radius: 6px;
    padding: 0.75rem 1rem;
    color: #1e40af;
    font-size: 0.875rem;
    margin-bottom: 0.5rem;
}

.alert-ok {
    background: #f0fdf4;
    border-left: 4px solid #16a34a;
    border-radius: 6px;
    padding: 0.75rem 1rem;
    color: #166534;
    font-size: 0.875rem;
}

.section-header {
    font-size: 1rem;
    font-weight: 600;
    color: #374151;
    margin-top: 1.5rem;
    margin-bottom: 0.75rem;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid #e5e7eb;
}

.sidebar-label {
    font-size: 0.78rem;
    font-weight: 600;
    color: #374151;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

/* Hide Streamlit branding */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ── Helpers ────────────────────────────────────────────────────────────────────

@st.cache_data(ttl=300)
def fetch_cities():
    try:
        return requests.get(f"{API_BASE}/cities").json()["cities"]
    except Exception:
        return ["Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai"]


@st.cache_data(ttl=300)
def fetch_products():
    try:
        return requests.get(f"{API_BASE}/products").json()["products"]
    except Exception:
        return ["Milk", "Bread", "Eggs", "Water", "Chips", "Juice", "Rice", "Noodles"]


@st.cache_data(ttl=60)
def fetch_data(city, product, limit=168):
    try:
        r = requests.get(f"{API_BASE}/data", params={"city": city, "product": product, "limit": limit})
        return pd.DataFrame(r.json())
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=60)
def fetch_compare(city, products_str, days=7):
    try:
        r = requests.get(f"{API_BASE}/compare", params={"city": city, "products": products_str, "days": days})
        return pd.DataFrame(r.json())
    except Exception:
        return pd.DataFrame()


def call_predict(payload):
    try:
        r = requests.post(f"{API_BASE}/predict", json=payload, timeout=30)
        if not r.ok:
            # Extract the actual error detail from FastAPI
            try:
                detail = r.json().get("detail", r.text)
            except Exception:
                detail = r.text
            return None, f"API Error {r.status_code}: {detail}"
        return r.json(), None
    except requests.exceptions.ConnectionError:
        return None, "Cannot connect to API. Make sure the backend is running on port 8000."
    except Exception as e:
        return None, str(e)


def fig_to_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
    buf.seek(0)
    return buf.read()


def set_chart_style(ax, fig):
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#fafafa")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#e5e7eb")
    ax.spines["bottom"].set_color("#e5e7eb")
    ax.tick_params(colors="#6b7280", labelsize=9)
    ax.xaxis.label.set_color("#6b7280")
    ax.yaxis.label.set_color("#6b7280")
    ax.title.set_color("#1a1a2e")
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.7, linestyle="--")
    ax.grid(axis="x", visible=False)


# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("<div style='font-size:1.1rem;font-weight:700;color:#1a1a2e;margin-bottom:0.25rem;'>Demand Forecasting</div>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:0.78rem;color:#6b7280;margin-bottom:1.5rem;'>Configure forecast parameters</div>", unsafe_allow_html=True)

    cities = fetch_cities()
    products = fetch_products()

    st.markdown("<div class='sidebar-label'>City</div>", unsafe_allow_html=True)
    selected_city = st.selectbox("City", cities, label_visibility="collapsed")

    st.markdown("<div class='sidebar-label' style='margin-top:0.75rem;'>Product</div>", unsafe_allow_html=True)
    selected_product = st.selectbox("Product", products, label_visibility="collapsed")

    st.markdown("<div class='sidebar-label' style='margin-top:0.75rem;'>Date</div>", unsafe_allow_html=True)
    selected_date = st.date_input("Date", value=date.today(), label_visibility="collapsed")

    st.markdown("<div class='sidebar-label' style='margin-top:0.75rem;'>Hour of Day</div>", unsafe_allow_html=True)
    selected_hour = st.slider("Hour", 0, 23, datetime.now().hour, label_visibility="collapsed")

    st.markdown("<div class='sidebar-label' style='margin-top:0.75rem;'>Festival Day</div>", unsafe_allow_html=True)
    is_festival = st.toggle("Festival Day", value=False, label_visibility="collapsed")

    st.markdown("<div class='sidebar-label' style='margin-top:0.75rem;'>Weather</div>", unsafe_allow_html=True)
    weather_map = {"Clear": 0, "Rain": 1, "Storm": 2}
    weather_label = st.selectbox("Weather", list(weather_map.keys()), label_visibility="collapsed")
    weather_val = weather_map[weather_label]

    st.markdown("<div class='sidebar-label' style='margin-top:0.75rem;'>Current Stock (optional)</div>", unsafe_allow_html=True)
    current_stock = st.number_input("Stock", min_value=0, value=0, step=10, label_visibility="collapsed")

    st.markdown("<div style='margin-top:1.5rem;'></div>", unsafe_allow_html=True)
    predict_btn = st.button("Run Forecast", type="primary", use_container_width=True)

# ── Header ─────────────────────────────────────────────────────────────────────

st.markdown("<div class='main-title'>Smart Demand Forecasting System</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-caption'>Demand prediction &nbsp;·&nbsp; Inventory optimization &nbsp;·&nbsp; Dynamic pricing</div>", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["Forecast", "Trends & Analysis", "Compare Products"])

# ── Tab 1: Forecast ────────────────────────────────────────────────────────────

with tab1:
    if predict_btn:
        dt_str = datetime.combine(selected_date, time(selected_hour, 0)).isoformat()
        payload = {
            "city": selected_city,
            "product": selected_product,
            "datetime_str": dt_str,
            "is_festival": int(is_festival),
            "weather": weather_val,
            "current_stock": current_stock if current_stock > 0 else None,
        }

        with st.spinner("Running forecast..."):
            result, error = call_predict(payload)

        if error:
            st.markdown(f"<div class='alert-high'>{error}</div>", unsafe_allow_html=True)
        else:
            st.markdown(
                f"<div style='font-size:0.85rem;color:#6b7280;margin-bottom:1rem;'>"
                f"Forecast for <strong>{selected_product}</strong> in <strong>{selected_city}</strong> "
                f"at {selected_hour:02d}:00 &nbsp;|&nbsp; "
                f"{'Festival day' if is_festival else 'Regular day'} &nbsp;|&nbsp; {weather_label}"
                f"</div>",
                unsafe_allow_html=True,
            )

            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown(f"""
                <div class='metric-card'>
                    <div class='metric-label'>Predicted Demand</div>
                    <div class='metric-value'>{result['predicted_demand']:.0f}</div>
                    <div class='metric-delta-neutral'>units</div>
                </div>""", unsafe_allow_html=True)

            with col2:
                st.markdown(f"""
                <div class='metric-card'>
                    <div class='metric-label'>Recommended Stock</div>
                    <div class='metric-value'>{result['recommended_stock']}</div>
                    <div class='metric-delta-neutral'>units (incl. 15% buffer)</div>
                </div>""", unsafe_allow_html=True)

            with col3:
                pct = result['price_change_pct']
                delta_class = "metric-delta-pos" if pct > 0 else ("metric-delta-neg" if pct < 0 else "metric-delta-neutral")
                delta_text = f"+{pct:.1f}% vs base" if pct > 0 else (f"{pct:.1f}% vs base" if pct != 0 else "No change from base")
                st.markdown(f"""
                <div class='metric-card'>
                    <div class='metric-label'>Suggested Price</div>
                    <div class='metric-value'>Rs. {result['suggested_price']:.2f}</div>
                    <div class='{delta_class}'>{delta_text}</div>
                </div>""", unsafe_allow_html=True)

            # Alerts
            st.markdown("<div class='section-header'>Alerts</div>", unsafe_allow_html=True)
            if result["alerts"]:
                for alert in result["alerts"]:
                    # Strip emojis from alert text
                    clean = alert.encode("ascii", "ignore").decode("ascii").strip()
                    # Classify by keyword
                    if "High Demand" in alert:
                        st.markdown(f"<div class='alert-high'>{clean}</div>", unsafe_allow_html=True)
                    elif "Overstock" in alert:
                        st.markdown(f"<div class='alert-warn'>{clean}</div>", unsafe_allow_html=True)
                    elif "Low Stock" in alert:
                        st.markdown(f"<div class='alert-warn'>{clean}</div>", unsafe_allow_html=True)
                    else:
                        st.markdown(f"<div class='alert-info'>{clean}</div>", unsafe_allow_html=True)
            else:
                st.markdown("<div class='alert-ok'>No alerts. Demand is within normal range.</div>", unsafe_allow_html=True)

            # Demand bar
            st.markdown("<div class='section-header'>Demand Level</div>", unsafe_allow_html=True)
            demand = result["predicted_demand"]
            max_val = max(demand * 2, 100)
            fig, ax = plt.subplots(figsize=(8, 1.2))
            set_chart_style(ax, fig)
            ax.barh([""], [demand], color="#2563eb", height=0.5)
            ax.barh([""], [max_val - demand], left=[demand], color="#e5e7eb", height=0.5)
            ax.set_xlim(0, max_val)
            ax.set_xlabel("Units")
            ax.grid(visible=False)
            ax.text(demand + max_val * 0.01, 0, f"{demand:.0f} units", va="center", color="#1a1a2e", fontsize=10, fontweight="600")
            st.pyplot(fig)
            plt.close(fig)

            # Download report
            st.markdown("<div class='section-header'>Export</div>", unsafe_allow_html=True)
            report = "\n".join([
                "Smart Demand Forecasting Report",
                "=" * 40,
                f"City            : {result['city']}",
                f"Product         : {result['product']}",
                f"Datetime        : {result['datetime_str']}",
                f"Weather         : {weather_label}",
                f"Festival Day    : {'Yes' if is_festival else 'No'}",
                "",
                f"Predicted Demand: {result['predicted_demand']:.0f} units",
                f"Recommended Stock: {result['recommended_stock']} units",
                f"Suggested Price : Rs. {result['suggested_price']:.2f} ({delta_text})",
                "",
                "Alerts:",
            ] + (
                [a.encode("ascii", "ignore").decode("ascii").strip() for a in result["alerts"]]
                if result["alerts"] else ["None"]
            ))
            st.download_button(
                label="Download Report",
                data=report,
                file_name=f"forecast_{selected_city}_{selected_product}.txt",
                mime="text/plain",
            )
    else:
        st.markdown(
            "<div style='color:#6b7280;font-size:0.9rem;margin-top:2rem;'>"
            "Configure the parameters in the sidebar and click <strong>Run Forecast</strong> to get started."
            "</div>",
            unsafe_allow_html=True,
        )

# ── Tab 2: Trends ──────────────────────────────────────────────────────────────

with tab2:
    st.markdown(f"<div class='section-header'>Hourly Demand — {selected_product} in {selected_city}</div>", unsafe_allow_html=True)

    df = fetch_data(selected_city, selected_product, limit=168)

    if df.empty:
        st.warning("No data available. Make sure the backend is running.")
    else:
        df["datetime"] = pd.to_datetime(df["datetime"])

        # Time series
        fig, ax = plt.subplots(figsize=(12, 3.5))
        set_chart_style(ax, fig)
        ax.plot(df["datetime"], df["demand"], color="#2563eb", linewidth=1.4)
        ax.fill_between(df["datetime"], df["demand"], alpha=0.08, color="#2563eb")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d %H:%M"))
        plt.xticks(rotation=40, fontsize=8)
        ax.set_title("Hourly Demand — Last 7 Days", fontsize=12, fontweight="600", pad=10)
        ax.set_ylabel("Units")
        st.pyplot(fig)
        st.download_button("Download Chart", data=fig_to_bytes(fig), file_name="demand_trend.png", mime="image/png")
        plt.close(fig)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("<div class='section-header'>Weekly Pattern</div>", unsafe_allow_html=True)
            day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
            df["dow"] = df["datetime"].dt.dayofweek
            weekly = df.groupby("dow")["demand"].mean().reindex(range(7))
            fig2, ax2 = plt.subplots(figsize=(5, 3))
            set_chart_style(ax2, fig2)
            colors = ["#dc2626" if i >= 5 else "#2563eb" for i in range(7)]
            ax2.bar(day_names, weekly.values, color=colors, width=0.6)
            ax2.set_title("Avg Demand by Day of Week", fontsize=11, fontweight="600", pad=8)
            ax2.set_ylabel("Avg Units")
            st.pyplot(fig2)
            plt.close(fig2)

        with col2:
            st.markdown("<div class='section-header'>Demand Distribution</div>", unsafe_allow_html=True)
            fig3, ax3 = plt.subplots(figsize=(5, 3))
            set_chart_style(ax3, fig3)
            sns.histplot(df["demand"], bins=30, kde=True, ax=ax3, color="#2563eb", alpha=0.6)
            ax3.set_title("Demand Distribution", fontsize=11, fontweight="600", pad=8)
            ax3.set_xlabel("Units")
            st.pyplot(fig3)
            plt.close(fig3)

        st.markdown("<div class='section-header'>Hourly Heatmap — Day x Hour</div>", unsafe_allow_html=True)
        df["hour"] = df["datetime"].dt.hour
        pivot = df.pivot_table(values="demand", index="dow", columns="hour", aggfunc="mean")
        pivot.index = [day_names[i] for i in pivot.index]
        fig4, ax4 = plt.subplots(figsize=(14, 2.8))
        fig4.patch.set_facecolor("#ffffff")
        sns.heatmap(pivot, cmap="Blues", ax=ax4, linewidths=0.3,
                    cbar_kws={"label": "Avg Demand", "shrink": 0.8})
        ax4.set_title("Avg Demand by Day and Hour", fontsize=11, fontweight="600", pad=8)
        ax4.set_xlabel("Hour of Day")
        ax4.set_ylabel("")
        st.pyplot(fig4)
        plt.close(fig4)

# ── Tab 3: Compare ─────────────────────────────────────────────────────────────

with tab3:
    st.markdown(f"<div class='section-header'>Multi-Product Comparison — {selected_city}</div>", unsafe_allow_html=True)

    compare_products = st.multiselect(
        "Select products to compare",
        options=products,
        default=products[:3],
    )
    compare_days = st.slider("Days to compare", 1, 14, 7)

    if compare_products:
        cdf = fetch_compare(selected_city, ",".join(compare_products), compare_days)

        if cdf.empty:
            st.warning("No comparison data available.")
        else:
            cdf["datetime"] = pd.to_datetime(cdf["datetime"])

            fig5, ax5 = plt.subplots(figsize=(12, 4))
            set_chart_style(ax5, fig5)
            palette = ["#2563eb", "#dc2626", "#16a34a", "#f59e0b", "#7c3aed", "#0891b2", "#be185d", "#92400e"]
            for i, prod in enumerate(compare_products):
                pdata = cdf[cdf["product"] == prod]
                ax5.plot(pdata["datetime"], pdata["demand"], label=prod,
                         color=palette[i % len(palette)], linewidth=1.5)
            ax5.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
            plt.xticks(rotation=40, fontsize=8)
            ax5.set_title(f"Demand Comparison — {selected_city} (Last {compare_days} days)",
                          fontsize=12, fontweight="600", pad=10)
            ax5.set_ylabel("Units")
            ax5.legend(frameon=True, fontsize=9)
            st.pyplot(fig5)
            st.download_button("Download Chart", data=fig_to_bytes(fig5), file_name="comparison.png", mime="image/png")
            plt.close(fig5)

            st.markdown("<div class='section-header'>Summary Statistics</div>", unsafe_allow_html=True)
            summary = (
                cdf.groupby("product")["demand"]
                .agg(["mean", "min", "max", "std"])
                .round(1)
                .rename(columns={"mean": "Avg", "min": "Min", "max": "Max", "std": "Std Dev"})
            )
            st.dataframe(summary, use_container_width=True)
    else:
        st.markdown("<div style='color:#6b7280;font-size:0.9rem;'>Select at least one product to compare.</div>", unsafe_allow_html=True)
