
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.preprocessing import prepare_forecast_features
from src.forecasting import load_artifacts, predict_demand


# =========================================================
# CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="GENESIS | Grid Intelligence",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "processed" / "grid_hourly_clean.csv"
METRICS_PATH = BASE_DIR / "reports" / "model_performance.json"

ALERT_THRESHOLD = 213500
EVALUATION_BREACH_THRESHOLD = 230000

PURPLE = "#B39DDB"
PINK = "#F4A6C1"
RED = "#F7B2B0"
DARK_PURPLE = "#594477"
DARK_TEXT = "#342B3D"
MUTED_TEXT = "#655A70"
BACKGROUND = "#FAF8FC"
GRID = "#E8E1ED"


# =========================================================
# PAGE STYLING
# =========================================================

st.markdown("""
<style>

/* Main page */
.stApp {
    background-color: #FAF8FC;
    color: #342B3D;
}

.block-container {
    max-width: 1500px;
    padding-top: 1.25rem;
    padding-bottom: 0.8rem;
    padding-left: 2rem;
    padding-right: 2rem;
}

/* Hide sidebar */
section[data-testid="stSidebar"] {
    display: none;
}

/* Top header */
.brand-title {
    font-size: 48px !important;
    font-weight: 850 !important;
    color: #594477 !important;
    line-height: 1.15 !important;
    letter-spacing: 1px !important;
    margin: 0 !important;
    padding: 0 !important;
}

.brand-header {
    padding-top: 1.5rem;
    padding-bottom: 1rem;
    margin-bottom: 0.5rem;
}

.brand-title {
    font-family: Arial, sans-serif;
    font-size: 48px !important;
    font-weight: 800 !important;
    color: #594477 !important;
    line-height: 1.3 !important;
    letter-spacing: 1.5px;
    margin: 0 !important;
    padding: 0 !important;
}

.brand-subtitle {
    font-size: 13px !important;
    font-weight: 600;
    letter-spacing: 2px;
    color: #81748F !important;
    margin-top: 5px !important;
}
}

/* Headings */
h1, h2, h3, h4 {
    color: #594477 !important;
    letter-spacing: -0.3px;
}

h1 {
    font-size: 2rem !important;
}

h2 {
    font-size: 1.3rem !important;
    margin-top: 0.5rem !important;
    margin-bottom: 0.5rem !important;
}

h3 {
    font-size: 1.05rem !important;
    margin-top: 0.4rem !important;
    margin-bottom: 0.35rem !important;
}

/* General text */
p, label, .stMarkdown {
    color: #51465E;
}

/* Navigation */
div[role="radiogroup"] {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-top: 0.1rem;
    margin-bottom: 0.3rem;
}

div[role="radiogroup"] label {
    background: #F0EAF8;
    border: 1px solid #E5D9EF;
    border-radius: 9px;
    padding: 0.4rem 0.9rem;
    color: #594477 !important;
    font-size: 0.9rem !important;
}

div[role="radiogroup"] label:hover {
    border-color: #B39DDB;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E9DFF2;
    border-radius: 11px;
    padding: 11px 14px;
}

[data-testid="stMetricLabel"] {
    color: #655A70 !important;
    font-size: 0.8rem !important;
}

[data-testid="stMetricValue"] {
    color: #594477 !important;
    font-size: 1.55rem !important;
}

/* Captions */
.stCaption {
    color: #655A70 !important;
}

/* Tables */
[data-testid="stDataFrame"] {
    border: 1px solid #E9DFF2;
    border-radius: 9px;
}

/* Alerts */
div[data-testid="stAlert"] {
    border-radius: 9px;
}

/* Dividers */
hr {
    border-color: #E9DFF2;
    margin-top: 0.5rem;
    margin-bottom: 0.65rem;
}

/* Buttons */
.stButton button {
    border-radius: 8px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# DATA AND MODEL LOADING
# =========================================================

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        return None

    data = pd.read_csv(DATA_PATH)

    if "Timestamp" not in data.columns:
        raise ValueError("The dataset does not contain a Timestamp column.")

    if "Demand (MW)" not in data.columns:
        raise ValueError("The dataset does not contain Demand (MW).")

    data["Timestamp"] = pd.to_datetime(
        data["Timestamp"],
        errors="coerce"
    )

    data["Demand (MW)"] = pd.to_numeric(
        data["Demand (MW)"],
        errors="coerce"
    )

    data = (
        data.dropna(subset=["Timestamp", "Demand (MW)"])
        .sort_values("Timestamp")
        .reset_index(drop=True)
    )

    return data


@st.cache_data
def load_metrics():
    if not METRICS_PATH.exists():
        return None

    with open(METRICS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_resource
def get_model():
    return load_artifacts()


@st.cache_data
def generate_forecast(data):
    features, future_timestamps = prepare_forecast_features(data)

    artifacts = get_model()
    forecast = predict_demand(features, artifacts)

    forecast = forecast.copy()

    if "Timestamp" in forecast.columns:
        forecast["Timestamp"] = pd.to_datetime(
            forecast["Timestamp"]
        )
    else:
        forecast.insert(
            0,
            "Timestamp",
            pd.to_datetime(future_timestamps)
        )

    required_columns = ["Timestamp", "P10", "P50", "P90"]

    missing = [
        column for column in required_columns
        if column not in forecast.columns
    ]

    if missing:
        raise ValueError(
            f"Forecast is missing required columns: {missing}"
        )

    forecast = forecast.sort_values("Timestamp").reset_index(drop=True)

    return forecast


df = load_data()
metrics = load_metrics()


# =========================================================
# CHART FORMATTING
# =========================================================

def style_chart(fig, height=330, legend=True):

    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor=BACKGROUND,
        plot_bgcolor="#FFFFFF",

        font=dict(
            family="Arial, sans-serif",
            size=12,
            color=DARK_TEXT
        ),

        margin=dict(
            l=55,
            r=20,
            t=35,
            b=45
        ),

        hovermode="x unified",
        showlegend=legend,

        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(
                color=DARK_TEXT,
                size=11
            )
        ),

        xaxis=dict(
            title_font=dict(
                color=DARK_TEXT,
                size=12
            ),
            tickfont=dict(
                color=DARK_TEXT,
                size=11
            ),
            showgrid=False,
            linecolor="#8C7D98",
            zeroline=False
        ),

        yaxis=dict(
            title_font=dict(
                color=DARK_TEXT,
                size=12
            ),
            tickfont=dict(
                color=DARK_TEXT,
                size=11
            ),
            gridcolor=GRID,
            linecolor="#8C7D98",
            zeroline=False
        )
    )

    return fig


# =========================================================
# HEADER AND SINGLE TOP NAVIGATION
# =========================================================

st.markdown("""
<div class="brand-header">
    <div class="brand-title">GENESIS</div>
    <div class="brand-subtitle">GRID INTELLIGENCE</div>
</div>
""", unsafe_allow_html=True)

page = st.radio(
    "Navigation",
    [
        "Overview",
        "24-Hour Forecast",
        "Peak-Load Alerts",
        "Model Performance"
    ],
    horizontal=True,
    label_visibility="collapsed",
    key="genesis_main_navigation"
)

st.markdown("---")


# =========================================================
# OVERVIEW
# =========================================================

if page == "Overview":

    if df is None:
        st.error("Dataset not found. Check data/processed/grid_hourly_clean.csv.")

    else:

        latest_demand = df["Demand (MW)"].iloc[-1]
        average_demand = df["Demand (MW)"].mean()
        maximum_demand = df["Demand (MW)"].max()

        st.subheader("Grid Overview")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Latest Recorded Demand",
            f"{latest_demand:,.0f} MW"
        )

        col2.metric(
            "Average Demand",
            f"{average_demand:,.0f} MW"
        )

        col3.metric(
            "Maximum Recorded Demand",
            f"{maximum_demand:,.0f} MW"
        )

        st.markdown("### Historical Electricity Demand")

        historical = (
            df.set_index("Timestamp")["Demand (MW)"]
            .resample("6h")
            .mean()
            .dropna()
            .reset_index()
        )

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=historical["Timestamp"],
                y=historical["Demand (MW)"],
                mode="lines",
                name="Electricity Demand",
                line=dict(
                    color=PURPLE,
                    width=2
                )
            )
        )

        style_chart(fig, height=330, legend=False)

        fig.update_layout(
            xaxis_title="Date",
            yaxis_title="Demand (MW)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            config={"displayModeBar": False}
        )


# =========================================================
# 24-HOUR FORECAST
# =========================================================

elif page == "24-Hour Forecast":

    st.subheader("24-Hour Demand Forecast")

    if df is None:
        st.error("Historical dataset not found.")

    else:

        try:

            forecast = generate_forecast(df)

            peak_idx = forecast["P50"].idxmax()
            low_idx = forecast["P50"].idxmin()

            peak_value = forecast.loc[peak_idx, "P50"]
            peak_time = forecast.loc[peak_idx, "Timestamp"]
            low_value = forecast.loc[low_idx, "P50"]

            st.caption(
                f"Forecast: {forecast['Timestamp'].min():%d %b %Y}"
                f"  |  Origin: {df['Timestamp'].max():%d %b %Y %H:%M}"
            )

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Predicted Peak",
                f"{peak_value:,.0f} MW"
            )

            c2.metric(
                "Peak Time",
                peak_time.strftime("%I:%M %p")
            )

            c3.metric(
                "Lowest Demand",
                f"{low_value:,.0f} MW"
            )

            # Forecast chart

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=forecast["Timestamp"],
                    y=forecast["P90"],
                    mode="lines",
                    line=dict(width=0),
                    showlegend=False,
                    hoverinfo="skip"
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=forecast["Timestamp"],
                    y=forecast["P10"],
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor="rgba(247,178,176,0.35)",
                    name="P10–P90 Interval"
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=forecast["Timestamp"],
                    y=forecast["P50"],
                    mode="lines+markers",
                    name="Median Forecast",
                    line=dict(
                        color=PURPLE,
                        width=3
                    ),
                    marker=dict(
                        size=5,
                        color=PURPLE
                    )
                )
            )

            style_chart(fig, height=350)

            fig.update_layout(
                xaxis_title="Forecast Time",
                yaxis_title="Demand (MW)"
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                config={"displayModeBar": False}
            )

            # Hourly forecast table

            display_forecast = forecast.copy()

            display_forecast["Timestamp"] = (
                display_forecast["Timestamp"].dt.strftime(
                    "%d %b %Y, %H:%M"
                )
            )

            display_forecast = display_forecast.rename(
                columns={
                    "Timestamp": "Time",
                    "Horizon": "Forecast Hour",
                    "P10": "Lower Estimate (MW)",
                    "P50": "Median Forecast (MW)",
                    "P90": "Upper Estimate (MW)"
                }
            )

            st.markdown("### Hourly Forecast")

            st.dataframe(
                display_forecast.round(2),
                use_container_width=True,
                hide_index=True,
                height=300
            )

            st.caption(
                "Forecast generated using the latest available historical "
                "data. It does not use a live grid data feed."
            )

        except Exception as e:
            st.error(f"Forecast generation failed: {e}")


# =========================================================
# PEAK-LOAD ALERTS
# =========================================================

elif page == "Peak-Load Alerts":

    st.subheader("Peak-Load Monitoring")

    if df is None:
        st.error("Historical dataset not found.")

    else:

        try:

            forecast = generate_forecast(df)

            peak_idx = forecast["P50"].idxmax()

            peak_demand = forecast.loc[peak_idx, "P50"]
            peak_time = forecast.loc[peak_idx, "Timestamp"]
            peak_upper = forecast.loc[peak_idx, "P90"]

            st.caption(
                f"Forecast date: {forecast['Timestamp'].min():%d %B %Y}"
                f"  |  Origin: {df['Timestamp'].max():%d %b %Y %H:%M}"
            )

            if peak_demand >= ALERT_THRESHOLD:

                st.warning(
                    "Early warning: predicted peak demand has crossed "
                    "the experimental alert threshold."
                )

            else:

                st.success(
                    "No early warning: predicted peak demand is below "
                    "the experimental alert threshold."
                )

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Predicted Daily Peak",
                f"{peak_demand:,.0f} MW"
            )

            c2.metric(
                "Predicted Peak Time",
                peak_time.strftime("%I:%M %p")
            )

            c3.metric(
                "P90 at Peak Hour",
                f"{peak_upper:,.0f} MW"
            )

            # Alert chart

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=forecast["Timestamp"],
                    y=forecast["P50"],
                    mode="lines+markers",
                    name="Median Demand",
                    line=dict(
                        color=PURPLE,
                        width=3
                    ),
                    marker=dict(size=5)
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=forecast["Timestamp"],
                    y=forecast["P90"],
                    mode="lines",
                    name="Upper Estimate (P90)",
                    line=dict(
                        color=PINK,
                        width=2,
                        dash="dot"
                    )
                )
            )

            fig.add_hline(
                y=ALERT_THRESHOLD,
                line_dash="dash",
                line_color="#C77C91",
                annotation_text="Early warning: 213,500 MW",
                annotation_position="bottom right",
                annotation_font_color=DARK_TEXT
            )

            fig.add_hline(
                y=EVALUATION_BREACH_THRESHOLD,
                line_dash="dash",
                line_color="#C65D65",
                annotation_text="Evaluation benchmark: 230,000 MW",
                annotation_position="top right",
                annotation_font_color=DARK_TEXT
            )

            style_chart(fig, height=350)

            fig.update_layout(
                xaxis_title="Forecast Time",
                yaxis_title="Demand (MW)"
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                config={"displayModeBar": False}
            )

            a1, a2 = st.columns(2)

            a1.metric(
                "Early-Warning Threshold",
                f"{ALERT_THRESHOLD:,.0f} MW"
            )

            a2.metric(
                "Distance to Evaluation Benchmark",
                f"{EVALUATION_BREACH_THRESHOLD - peak_demand:,.0f} MW"
            )

            st.caption(
                "These are experimental research thresholds, not official "
                "grid operating limits. The early-warning threshold was "
                "selected using validation data."
            )

        except Exception as e:
            st.error(f"Peak-load analysis failed: {e}")


# =========================================================
# MODEL PERFORMANCE
# =========================================================

elif page == "Model Performance":

    st.subheader("Model Performance")

    if metrics is None:

        st.error(
            "Performance report not found. Check "
            "reports/model_performance.json."
        )

    else:

        required_metrics = [
            "observations",
            "mae",
            "rmse",
            "mape",
            "wape",
            "bias",
            "interval_coverage",
            "average_interval_width",
            "daily_peak_mae",
            "daily_peak_rmse",
            "daily_peak_bias",
            "exact_peak_hour_accuracy",
            "within_one_hour_accuracy",
            "average_peak_time_error"
        ]

        missing_metrics = [
            key for key in required_metrics
            if key not in metrics
        ]

        if missing_metrics:

            st.error(
                f"The performance report is missing: {missing_metrics}"
            )

        else:

            st.caption(
                f"Held-out test observations: {metrics['observations']:,}"
            )

            # Demand accuracy

            st.markdown("### Demand Forecast Accuracy")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "MAE",
                f"{metrics['mae']:,.0f} MW"
            )

            c2.metric(
                "RMSE",
                f"{metrics['rmse']:,.0f} MW"
            )

            c3.metric(
                "MAPE",
                f"{metrics['mape']:.2f}%"
            )

            c4.metric(
                "WAPE",
                f"{metrics['wape']:.2f}%"
            )

            c5, c6, c7 = st.columns(3)

            c5.metric(
                "Prediction Bias",
                f"{metrics['bias']:+,.0f} MW"
            )

            c6.metric(
                "P10–P90 Coverage",
                f"{metrics['interval_coverage']:.2f}%"
            )

            c7.metric(
                "Average Interval Width",
                f"{metrics['average_interval_width']:,.0f} MW"
            )

            # Interval coverage

            st.markdown("### Prediction Interval Coverage")

            coverage = metrics["interval_coverage"]

            fig = go.Figure()

            fig.add_trace(
                go.Bar(
                    x=["Observed", "Target"],
                    y=[coverage, 80],
                    marker_color=[PURPLE, PINK],
                    text=[
                        f"{coverage:.2f}%",
                        "80%"
                    ],
                    textposition="outside",
                    textfont=dict(
                        color=DARK_TEXT,
                        size=12
                    )
                )
            )

            style_chart(fig, height=260, legend=False)

            fig.update_layout(
                yaxis_title="Coverage (%)",
                yaxis=dict(
                    range=[0, 100],
                    dtick=20,
                    tickfont=dict(
                        color=DARK_TEXT,
                        size=11
                    ),
                    gridcolor=GRID
                ),
                xaxis_title="",
                bargap=0.55
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                config={"displayModeBar": False}
            )

            # Daily peak performance

            st.markdown("### Daily Peak Forecast")

            p1, p2, p3 = st.columns(3)

            p1.metric(
                "Daily Peak MAE",
                f"{metrics['daily_peak_mae']:,.0f} MW"
            )

            p2.metric(
                "Daily Peak RMSE",
                f"{metrics['daily_peak_rmse']:,.0f} MW"
            )

            p3.metric(
                "Daily Peak Bias",
                f"{metrics['daily_peak_bias']:+,.0f} MW"
            )

            p4, p5, p6 = st.columns(3)

            p4.metric(
                "Exact Peak-Hour Accuracy",
                f"{metrics['exact_peak_hour_accuracy']:.2f}%"
            )

            p5.metric(
                "Within One Hour",
                f"{metrics['within_one_hour_accuracy']:.2f}%"
            )

            p6.metric(
                "Average Peak-Time Error",
                f"{metrics['average_peak_time_error']:.2f} hours"
            )

            st.caption(
                "Daily peak metrics use 80 complete day-ahead forecasts "
                "from the held-out test period. Observed interval coverage "
                "is below the 80% target."
            )


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.caption(
    "GENESIS | Smart Grid Electricity Forecasting & Renewable Energy Analysis"
)
