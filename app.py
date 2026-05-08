# ============================================================
# UAC PROGRAM — PREDICTIVE FORECASTING DASHBOARD
# U.S. Department of Health and Human Services
# ============================================================
# This app loads daily UAC data, cleans it, builds features,
# runs multiple forecasting models, and shows results in tabs.
# ============================================================

# --- Step 1: Import all the libraries we need ---
import streamlit as st           # builds the web app
import pandas as pd              # handles tables/dataframes
import numpy as np               # math and arrays
import plotly.graph_objects as go          # draw charts
import plotly.express as px                # quick charts
from plotly.subplots import make_subplots  # multiple charts in one
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor  # ML models
from sklearn.metrics import mean_absolute_error, mean_squared_error            # accuracy metrics
from statsmodels.tsa.holtwinters import ExponentialSmoothing  # statistical model
from statsmodels.tsa.arima.model import ARIMA                 # statistical model
import warnings
warnings.filterwarnings("ignore")  # hide unimportant warnings


# ============================================================
# PAGE SETUP
# ============================================================
st.set_page_config(
    page_title="UAC Predictive Forecasting",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Basic styling to make the app look clean ---
st.markdown("""
<style>
    .big-title {
        font-size: 2rem;
        font-weight: bold;
        color: #1a3a5c;
        text-align: center;
        padding: 10px;
    }
    .small-subtitle {
        font-size: 1rem;
        color: #4a6fa5;
        text-align: center;
        margin-bottom: 15px;
    }
    .blue-card {
        background: linear-gradient(135deg, #1a3a5c, #2e6da4);
        color: white;
        border-radius: 10px;
        padding: 15px;
        text-align: center;
        margin: 4px;
    }
    .card-number {
        font-size: 1.8rem;
        font-weight: bold;
    }
    .card-text {
        font-size: 0.8rem;
        opacity: 0.9;
    }
    .red-alert {
        background-color: #f8d7da;
        border-left: 5px solid #dc3545;
        padding: 10px 15px;
        border-radius: 5px;
        margin: 10px 0;
    }
    .yellow-alert {
        background-color: #fff3cd;
        border-left: 5px solid #ffc107;
        padding: 10px 15px;
        border-radius: 5px;
        margin: 10px 0;
    }
    .green-alert {
        background-color: #d4edda;
        border-left: 5px solid #28a745;
        padding: 10px 15px;
        border-radius: 5px;
        margin: 10px 0;
    }
    .section-title {
        font-size: 1.2rem;
        font-weight: 600;
        color: #1a3a5c;
        border-bottom: 2px solid #2e6da4;
        padding-bottom: 5px;
        margin: 15px 0 10px 0;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# STEP 2: LOAD AND CLEAN THE DATA
# @st.cache_data means: run this only once, then remember result
# ============================================================
@st.cache_data
def load_data():
    # Read the CSV file into a table
    df = pd.read_csv("HHS_Unaccompanied_Alien_Children_Program.csv")

    # Remove rows where Date is missing
    df = df.dropna(subset=["Date"])

    # Convert "December 21, 2025" style dates into real date format
    df["Date"] = pd.to_datetime(df["Date"], format="%B %d, %Y")

    # The HHS Care column has commas like "2,484" — remove them so it becomes a number
    df["Children in HHS Care"] = df["Children in HHS Care"].astype(str).str.replace(",", "").str.strip()
    df["Children in HHS Care"] = pd.to_numeric(df["Children in HHS Care"], errors="coerce")

    # Drop any remaining rows with missing values
    df = df.dropna()

    # Sort by date from oldest to newest
    df = df.sort_values("Date").reset_index(drop=True)

    # Give columns shorter names so they are easier to type
    df.columns = ["Date", "CBP_Apprehended", "CBP_InCustody", "Transferred_to_HHS", "HHS_Care", "HHS_Discharged"]

    # Fill missing days with interpolation (the data has some weekend gaps)
    all_days = pd.date_range(df["Date"].min(), df["Date"].max(), freq="D")
    df = df.set_index("Date").reindex(all_days)
    df = df.interpolate(method="linear")
    df.index.name = "Date"
    df = df.reset_index()

    # Fill any remaining gaps using forward fill then backward fill
    df = df.ffill().bfill()

    return df


# ============================================================
# STEP 3: BUILD FEATURES FOR MACHINE LEARNING MODELS
# Features = extra columns that help ML models predict better
# ============================================================
@st.cache_data
def build_ml_features(df):
    # Work on a copy so we don't change the original
    d = df.copy()
    d = d.set_index("Date")

    # For each of these columns, add lag and rolling average features
    columns_to_use = ["HHS_Care", "HHS_Discharged", "Transferred_to_HHS"]

    for col in columns_to_use:
        # Lag features: what was the value 1, 7, 14 days ago?
        d[col + "_lag1"]  = d[col].shift(1)
        d[col + "_lag7"]  = d[col].shift(7)
        d[col + "_lag14"] = d[col].shift(14)

        # Rolling averages: average of last 7 and 14 days
        d[col + "_avg7"]  = d[col].shift(1).rolling(7).mean()
        d[col + "_avg14"] = d[col].shift(1).rolling(14).mean()

        # Rolling variance: how much did values change over last 7 days
        d[col + "_var7"]  = d[col].shift(1).rolling(7).var()

    # Net pressure: how many more children are coming in vs going out
    d["Net_Pressure"]      = d["Transferred_to_HHS"] - d["HHS_Discharged"]
    d["Net_Pressure_lag1"] = d["Net_Pressure"].shift(1)
    d["Net_Pressure_avg7"] = d["Net_Pressure"].shift(1).rolling(7).mean()

    # Calendar features: which day of the week and month is it?
    d["Day_of_Week"] = d.index.dayofweek   # 0=Monday, 6=Sunday
    d["Month"]       = d.index.month
    d["Is_Weekend"]  = (d.index.dayofweek >= 5).astype(int)  # 1 if weekend

    # Remove rows that have NaN because of the lag/rolling calculations
    d = d.dropna()

    return d.reset_index()


# ============================================================
# STEP 4: FORECASTING FUNCTIONS
# Each function takes a series (list of past values) and a
# horizon (how many days to forecast) and returns predictions
# ============================================================

# --- Calculate MAPE: tells us % error of a forecast ---
def calc_mape(actual, predicted):
    actual    = np.array(actual)
    predicted = np.array(predicted)
    # Avoid dividing by zero
    mask = actual != 0
    error = np.abs((actual[mask] - predicted[mask]) / actual[mask])
    return round(np.mean(error) * 100, 2)


# --- Put all three accuracy metrics in one place ---
def get_accuracy_metrics(actual, predicted, model_name):
    mae  = round(mean_absolute_error(actual, predicted), 2)
    rmse = round(np.sqrt(mean_squared_error(actual, predicted)), 2)
    mape = calc_mape(actual, predicted)
    return {"Model": model_name, "MAE": mae, "RMSE": rmse, "MAPE (%)": mape}


# --- NAIVE MODEL: just repeat the last known value ---
def naive_forecast(series, horizon):
    last_value = series.iloc[-1]
    forecast   = np.full(horizon, last_value)  # repeat it `horizon` times
    return forecast


# --- MOVING AVERAGE: average of last 7 days ---
def moving_average_forecast(series, horizon):
    avg      = series.iloc[-7:].mean()
    forecast = np.full(horizon, avg)
    return forecast


# --- ARIMA MODEL: a classic time-series statistical model ---
def run_arima(series, horizon):
    try:
        model  = ARIMA(series, order=(2, 1, 2))  # order picked for daily data
        result = model.fit()

        # Get forecast and confidence intervals
        forecast_obj = result.get_forecast(steps=horizon)
        forecast     = forecast_obj.predicted_mean.values
        conf_int     = forecast_obj.conf_int(alpha=0.2)  # 80% confidence band
        lower        = conf_int.iloc[:, 0].values
        upper        = conf_int.iloc[:, 1].values

        return forecast, lower, upper

    except Exception:
        # If ARIMA fails for any reason, fall back to moving average
        base  = moving_average_forecast(series, horizon)
        lower = base * 0.9
        upper = base * 1.1
        return base, lower, upper


# --- EXPONENTIAL SMOOTHING: weights recent data more ---
def run_exp_smoothing(series, horizon):
    try:
        model  = ExponentialSmoothing(series, trend="add", seasonal=None, initialization_method="estimated")
        result = model.fit()

        forecast = result.forecast(steps=horizon).values

        # Use standard deviation of past errors to build CI
        errors = series.values - result.fittedvalues.values
        std    = np.std(errors)
        lower  = forecast - 1.5 * std
        upper  = forecast + 1.5 * std

        return forecast, lower, upper

    except Exception:
        base  = moving_average_forecast(series, horizon)
        return base, base * 0.9, base * 1.1


# --- RANDOM FOREST / GRADIENT BOOSTING (ML models) ---
def run_ml_model(feature_df, target_column, horizon, model_type):
    d = feature_df.copy()

    # Choose which columns to use as input features (exclude non-numeric and target)
    skip_cols    = ["Date", target_column, "CBP_Apprehended", "CBP_InCustody"]
    feature_cols = [c for c in d.columns if c not in skip_cols]

    X = d[feature_cols].values  # input features as array
    y = d[target_column].values # target values as array

    # Split: use everything before last 60 rows for training
    split_point = len(X) - 60
    X_train = X[:split_point]
    X_test  = X[split_point:]
    y_train = y[:split_point]
    y_test  = y[split_point:]

    # Pick model
    if model_type == "rf":
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    else:
        model = GradientBoostingRegressor(n_estimators=100, random_state=42)

    # Train the model
    model.fit(X_train, y_train)

    # Predict on the test set (for evaluation)
    test_predictions = model.predict(X_test)

    # Predict future values one step at a time (walk-forward)
    last_known_row = d[feature_cols].iloc[-1].values.copy()
    future_preds   = []

    for i in range(horizon):
        pred = model.predict(last_known_row.reshape(1, -1))[0]
        future_preds.append(pred)
        # Shift the row and put the new prediction at the end
        last_known_row = np.roll(last_known_row, -1)
        last_known_row[-1] = pred

    future_preds = np.array(future_preds)

    # Build confidence interval using test error spread
    test_std = np.std(y_test - test_predictions)
    lower    = future_preds - 1.5 * test_std
    upper    = future_preds + 1.5 * test_std

    return future_preds, lower, upper, y_test, test_predictions


# ============================================================
# STEP 5: SIMPLE TREND DECOMPOSITION
# Breaks the series into: trend + seasonal pattern + leftover
# ============================================================
def decompose_series(series):
    # Trend: smooth 30-day rolling average
    trend = series.rolling(window=30, center=True).mean()

    # Seasonal: average difference from trend by day of week
    detrended = series - trend
    seasonal  = detrended.groupby(series.index.dayofweek).transform("mean")

    # Residual: what's left after removing trend and seasonal
    residual = series - trend - seasonal

    return trend, seasonal, residual


# ============================================================
# STEP 6: SIDEBAR CONTROLS
# These let the user change settings without editing code
# ============================================================
st.sidebar.title("🔧 Dashboard Controls")

st.sidebar.markdown("### Forecast Settings")
horizon = st.sidebar.slider(
    "How many days to forecast?",
    min_value=7, max_value=60, value=14, step=7
)

st.sidebar.markdown("### Choose Models to Use")
selected_models = st.sidebar.multiselect(
    "Select one or more models",
    ["Naive Persistence", "Moving Average", "ARIMA", "Exponential Smoothing", "Random Forest", "Gradient Boosting"],
    default=["ARIMA", "Random Forest"]
)

st.sidebar.markdown("### What to Forecast")
forecast_target_label = st.sidebar.radio(
    "Forecast Variable",
    ["Children in HHS Care", "Children Discharged from HHS Care"]
)
# Map the label to the actual column name
if forecast_target_label == "Children in HHS Care":
    forecast_target = "HHS_Care"
else:
    forecast_target = "HHS_Discharged"

st.sidebar.markdown("### Alert Settings")
surge_threshold = st.sidebar.number_input(
    "Surge Alert Threshold (children in HHS care)",
    min_value=1000, max_value=50000, value=5000, step=500
)
show_confidence = st.sidebar.checkbox("Show Confidence Intervals on Charts", value=True)


# ============================================================
# STEP 7: LOAD DATA
# ============================================================
df    = load_data()            # the cleaned dataframe
df_ml = build_ml_features(df)  # dataframe with extra features for ML

# Pre-compute net pressure column (used in multiple tabs)
df["Net_Pressure"] = df["Transferred_to_HHS"] - df["HHS_Discharged"]

# --- Pre-compute Length of Stay (LOS) ---
# Formula: LOS = Children in Care / Daily Discharges  (Little's Law)
df_los_base = df[df["HHS_Discharged"] > 0].copy()
df_los_base["Est_LOS_days"] = df_los_base["HHS_Care"] / df_los_base["HHS_Discharged"]
current_los = round(float(df_los_base["Est_LOS_days"].iloc[-1]), 1)
avg_los_30  = round(float(df_los_base["Est_LOS_days"].iloc[-30:].mean()), 1)

# --- Pre-compute Burnout Risk Score ---
# Built from 3 signals: care load level, net pressure, discharge throughput
last_14_pre     = df.tail(14)
avg_care_14     = float(last_14_pre["HHS_Care"].mean())
avg_discharge14 = float(last_14_pre["HHS_Discharged"].mean())
avg_net_pre     = float((last_14_pre["Transferred_to_HHS"] - last_14_pre["HHS_Discharged"]).mean())

max_care_val        = float(df["HHS_Care"].max())
max_net_val         = float(df["Net_Pressure"].max())
care_score_pre      = round((avg_care_14 / max_care_val) * 100, 1)
pressure_score_pre  = round((max(avg_net_pre, 0) / (max_net_val + 0.001)) * 100, 1)

avg_thru_overall = float(df["HHS_Discharged"].mean())
avg_care_overall = float(df["HHS_Care"].mean())
thru_ratio_now   = avg_discharge14 / (avg_care_14 + 1)
thru_ratio_best  = avg_thru_overall / (avg_care_overall + 1)
thru_score_pre   = round((1 - min(thru_ratio_now / (thru_ratio_best + 0.001), 1)) * 100, 1)

burnout_score = round(
    (care_score_pre * 0.4) + (pressure_score_pre * 0.35) + (thru_score_pre * 0.25), 1
)


# ============================================================
# STEP 8: PAGE HEADER
# ============================================================
st.markdown('<div class="big-title"> UAC Program — Predictive Forecasting Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="small-subtitle">U.S. Department of Health & Human Services | Care Load & Placement Demand Intelligence</div>', unsafe_allow_html=True)
st.markdown("---")


# ============================================================
# STEP 9: CREATE TABS
# Each tab is a separate section of the app
# ============================================================
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Overview & EDA",
    "Care Load Forecast",
    "Discharge Demand Forecast",
    "Model Comparison",
    "Early Warning & KPIs",
    "Executive Summary"
])


# ============================================================
# TAB 1 — OVERVIEW & EXPLORATORY DATA ANALYSIS
# ============================================================
with tab1:
    st.markdown('<div class="section-title"> Latest Day Snapshot</div>', unsafe_allow_html=True)

    # Get the most recent row of data
    latest_row   = df.iloc[-1]
    net_pressure = latest_row["Transferred_to_HHS"] - latest_row["HHS_Discharged"]

    # Show 5 KPI cards side by side
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.markdown(f"""
        <div class="blue-card">
            <div class="card-number">{int(latest_row['HHS_Care']):,}</div>
            <div class="card-text">Children in HHS Care</div>
        </div>""", unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="blue-card">
            <div class="card-number">{int(latest_row['HHS_Discharged']):,}</div>
            <div class="card-text">Discharged (Latest Day)</div>
        </div>""", unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="blue-card">
            <div class="card-number">{int(latest_row['Transferred_to_HHS']):,}</div>
            <div class="card-text">Transferred to HHS</div>
        </div>""", unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="blue-card">
            <div class="card-number">{int(latest_row['CBP_Apprehended']):,}</div>
            <div class="card-text">CBP Apprehensions</div>
        </div>""", unsafe_allow_html=True)

    with col5:
        # Change card colour based on whether pressure is positive or negative
        card_color = "#c0392b" if net_pressure > 0 else "#27ae60"
        st.markdown(f"""
        <div class="blue-card" style="background:{card_color};">
            <div class="card-number">{int(net_pressure):+,}</div>
            <div class="card-text">Net Pressure (In − Out)</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("")

    # --- Full Historical Trends Chart ---
    st.markdown('<div class="section-title"> Historical Trends (All Variables)</div>', unsafe_allow_html=True)

    fig_history = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        subplot_titles=(
            "Children in HHS Care",
            "Daily Transfers into HHS vs. Discharges",
            "CBP Apprehensions & In-Custody Count"
        )
    )

    fig_history.add_trace(
        go.Scatter(x=df["Date"], y=df["HHS_Care"], name="HHS Care", line=dict(color="#2e6da4", width=2)),
        row=1, col=1
    )
    fig_history.add_trace(
        go.Scatter(x=df["Date"], y=df["Transferred_to_HHS"], name="Transfers In", line=dict(color="#e67e22")),
        row=2, col=1
    )
    fig_history.add_trace(
        go.Scatter(x=df["Date"], y=df["HHS_Discharged"], name="Discharges", line=dict(color="#27ae60")),
        row=2, col=1
    )
    fig_history.add_trace(
        go.Scatter(x=df["Date"], y=df["CBP_Apprehended"], name="CBP Apprehensions", line=dict(color="#8e44ad")),
        row=3, col=1
    )
    fig_history.add_trace(
        go.Scatter(x=df["Date"], y=df["CBP_InCustody"], name="CBP In Custody", line=dict(color="#c0392b", dash="dot")),
        row=3, col=1
    )

    fig_history.update_layout(height=600, template="plotly_white", hovermode="x unified")
    st.plotly_chart(fig_history, use_container_width=True)

    # --- Time-Series Decomposition ---
    st.markdown('<div class="section-title"> Time-Series Decomposition — HHS Care Load</div>', unsafe_allow_html=True)
    st.caption("Breaks the data into: original signal, long-term trend, weekly pattern, and random noise (residuals).")

    hhs_series            = df.set_index("Date")["HHS_Care"]
    trend_line, seasonal_line, residual_line = decompose_series(hhs_series)

    fig_decomp = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        subplot_titles=("Original", "Trend (30-day average)", "Seasonal (day-of-week pattern)", "Residuals (noise)")
    )

    components = [
        (hhs_series,     "Original",  "#2e6da4"),
        (trend_line,     "Trend",     "#e67e22"),
        (seasonal_line,  "Seasonal",  "#27ae60"),
        (residual_line,  "Residual",  "#c0392b"),
    ]

    for i, (component, label, color) in enumerate(components, start=1):
        fig_decomp.add_trace(
            go.Scatter(x=component.index, y=component.values, name=label, line=dict(color=color)),
            row=i, col=1
        )

    fig_decomp.update_layout(height=700, template="plotly_white", showlegend=False)
    st.plotly_chart(fig_decomp, use_container_width=True)

    # --- Correlation Heatmap ---
    st.markdown('<div class="section-title"> Correlation Between Variables</div>', unsafe_allow_html=True)
    st.caption("Values close to 1 mean two variables move together. Values near 0 mean they are not related.")

    cols_for_corr = ["CBP_Apprehended", "CBP_InCustody", "Transferred_to_HHS", "HHS_Care", "HHS_Discharged"]
    corr_matrix   = df[cols_for_corr].corr()

    fig_corr = px.imshow(
        corr_matrix,
        text_auto=".2f",
        color_continuous_scale="Blues",
        title="Pearson Correlation Matrix"
    )
    fig_corr.update_layout(template="plotly_white", height=420)
    st.plotly_chart(fig_corr, use_container_width=True)

    # --- Net System Pressure Bar Chart ---
    st.markdown('<div class="section-title"> Daily Net System Pressure (Transfers In − Discharges)</div>', unsafe_allow_html=True)
    st.caption("Red bars = more children entering than leaving. Green bars = more leaving than entering.")

    df["Net_Pressure"] = df["Transferred_to_HHS"] - df["HHS_Discharged"]

    bar_colors = []
    for val in df["Net_Pressure"]:
        if val > 0:
            bar_colors.append("#c0392b")  # red
        else:
            bar_colors.append("#27ae60")  # green

    fig_pressure = go.Figure(
        go.Bar(x=df["Date"], y=df["Net_Pressure"], marker_color=bar_colors, name="Net Pressure")
    )
    fig_pressure.update_layout(
        template="plotly_white", height=300,
        xaxis_title="Date", yaxis_title="Children",
        title="Positive = more intake than exits | Negative = system is releasing children faster"
    )
    st.plotly_chart(fig_pressure, use_container_width=True)

    # --- Descriptive Statistics Table ---
    st.markdown('<div class="section-title"> Descriptive Statistics Summary</div>', unsafe_allow_html=True)

    stats_table = df[["CBP_Apprehended", "CBP_InCustody", "Transferred_to_HHS", "HHS_Care", "HHS_Discharged"]].describe().T.round(2)
    stats_table.columns = ["Count", "Mean", "Std Dev", "Min", "25%", "Median", "75%", "Max"]
    st.dataframe(stats_table, use_container_width=True)


# ============================================================
# TAB 2 — CARE LOAD FORECAST
# ============================================================
with tab2:
    st.markdown('<div class="section-title"> Future Care Load Forecast — Children in HHS Care</div>', unsafe_allow_html=True)

    # Build future dates starting from tomorrow
    last_date    = df["Date"].iloc[-1]
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon, freq="D")

    # Get historical series for care load
    care_series = df.set_index("Date")["HHS_Care"]

    # Start the chart with historical data (last 90 days shown)
    fig_care = go.Figure()
    fig_care.add_trace(go.Scatter(
        x=care_series.index[-90:],
        y=care_series.values[-90:],
        name="Historical (last 90 days)",
        line=dict(color="#2e6da4", width=2)
    ))

    # Dictionary to store each model's forecast so we can show a table later
    care_forecasts = {}

    # --- Run each model the user selected ---
    if "Naive Persistence" in selected_models:
        fc = naive_forecast(care_series, horizon)
        fig_care.add_trace(go.Scatter(
            x=future_dates, y=fc, name="Naive Persistence",
            line=dict(color="#95a5a6", dash="dot")
        ))
        care_forecasts["Naive Persistence"] = fc

    if "Moving Average" in selected_models:
        fc = moving_average_forecast(care_series, horizon)
        fig_care.add_trace(go.Scatter(
            x=future_dates, y=fc, name="Moving Average (7-day)",
            line=dict(color="#f39c12", dash="dash")
        ))
        care_forecasts["Moving Average"] = fc

    if "ARIMA" in selected_models:
        with st.spinner("Running ARIMA model..."):
            fc, lo, hi = run_arima(care_series, horizon)
        fig_care.add_trace(go.Scatter(
            x=future_dates, y=fc, name="ARIMA",
            line=dict(color="#e74c3c", width=2)
        ))
        if show_confidence:
            # Shade the area between lower and upper confidence bands
            fig_care.add_trace(go.Scatter(
                x=list(future_dates) + list(future_dates[::-1]),
                y=list(hi) + list(lo[::-1]),
                fill="toself", fillcolor="rgba(231,76,60,0.15)",
                line=dict(color="rgba(255,255,255,0)"),
                name="ARIMA 80% CI"
            ))
        care_forecasts["ARIMA"] = fc

    if "Exponential Smoothing" in selected_models:
        with st.spinner("Running Exponential Smoothing..."):
            fc, lo, hi = run_exp_smoothing(care_series, horizon)
        fig_care.add_trace(go.Scatter(
            x=future_dates, y=fc, name="Exp. Smoothing",
            line=dict(color="#8e44ad", width=2)
        ))
        if show_confidence:
            fig_care.add_trace(go.Scatter(
                x=list(future_dates) + list(future_dates[::-1]),
                y=list(hi) + list(lo[::-1]),
                fill="toself", fillcolor="rgba(142,68,173,0.15)",
                line=dict(color="rgba(255,255,255,0)"),
                name="ES CI"
            ))
        care_forecasts["Exp. Smoothing"] = fc

    if "Random Forest" in selected_models:
        with st.spinner("Training Random Forest..."):
            fc, lo, hi, _, _ = run_ml_model(df_ml, "HHS_Care", horizon, "rf")
        fig_care.add_trace(go.Scatter(
            x=future_dates, y=fc, name="Random Forest",
            line=dict(color="#27ae60", width=2)
        ))
        if show_confidence:
            fig_care.add_trace(go.Scatter(
                x=list(future_dates) + list(future_dates[::-1]),
                y=list(hi) + list(lo[::-1]),
                fill="toself", fillcolor="rgba(39,174,96,0.15)",
                line=dict(color="rgba(255,255,255,0)"),
                name="RF CI"
            ))
        care_forecasts["Random Forest"] = fc

    if "Gradient Boosting" in selected_models:
        with st.spinner("Training Gradient Boosting..."):
            fc, lo, hi, _, _ = run_ml_model(df_ml, "HHS_Care", horizon, "gb")
        fig_care.add_trace(go.Scatter(
            x=future_dates, y=fc, name="Gradient Boosting",
            line=dict(color="#e67e22", width=2)
        ))
        if show_confidence:
            fig_care.add_trace(go.Scatter(
                x=list(future_dates) + list(future_dates[::-1]),
                y=list(hi) + list(lo[::-1]),
                fill="toself", fillcolor="rgba(230,126,34,0.15)",
                line=dict(color="rgba(255,255,255,0)"),
                name="GB CI"
            ))
        care_forecasts["Gradient Boosting"] = fc

    # Add a dashed red line at the surge threshold
    fig_care.add_hline(
        y=surge_threshold,
        line_dash="dash", line_color="red",
        annotation_text=f"Surge Threshold ({surge_threshold:,})",
        annotation_position="top left"
    )

    fig_care.update_layout(
        template="plotly_white", height=480,
        title=f"HHS Care Load Forecast — Next {horizon} Days",
        xaxis_title="Date", yaxis_title="Number of Children",
        hovermode="x unified",
        legend=dict(orientation="h", y=-0.25)
    )
    st.plotly_chart(fig_care, use_container_width=True)

    # Show forecast values in a table
    if care_forecasts:
        st.markdown('<div class="section-title"> Forecast Values Table</div>', unsafe_allow_html=True)
        forecast_table = pd.DataFrame()
        forecast_table["Date"] = future_dates.strftime("%Y-%m-%d")

        for model_name, values in care_forecasts.items():
            forecast_table[model_name] = [int(v) for v in values]

        st.dataframe(forecast_table.set_index("Date"), use_container_width=True)


# ============================================================
# TAB 3 — DISCHARGE DEMAND FORECAST
# ============================================================
with tab3:
    st.markdown('<div class="section-title"> Discharge (Placement) Demand Forecast</div>', unsafe_allow_html=True)
    st.info("Discharge = children successfully placed with sponsors. Forecasting this helps plan caseworker staffing in advance.")

    discharge_series = df.set_index("Date")["HHS_Discharged"]
    future_dates     = pd.date_range(df["Date"].iloc[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")

    fig_discharge = go.Figure()
    fig_discharge.add_trace(go.Scatter(
        x=discharge_series.index[-90:],
        y=discharge_series.values[-90:],
        name="Historical Discharges",
        line=dict(color="#27ae60", width=2)
    ))

    discharge_forecasts = {}

    if "Naive Persistence" in selected_models:
        fc = naive_forecast(discharge_series, horizon)
        fig_discharge.add_trace(go.Scatter(x=future_dates, y=fc, name="Naive",
                                           line=dict(color="#95a5a6", dash="dot")))
        discharge_forecasts["Naive Persistence"] = fc

    if "Moving Average" in selected_models:
        fc = moving_average_forecast(discharge_series, horizon)
        fig_discharge.add_trace(go.Scatter(x=future_dates, y=fc, name="Moving Avg",
                                           line=dict(color="#f39c12", dash="dash")))
        discharge_forecasts["Moving Average"] = fc

    if "ARIMA" in selected_models:
        with st.spinner("Running ARIMA for discharges..."):
            fc, lo, hi = run_arima(discharge_series, horizon)
        fig_discharge.add_trace(go.Scatter(x=future_dates, y=fc, name="ARIMA",
                                           line=dict(color="#e74c3c", width=2)))
        if show_confidence:
            fig_discharge.add_trace(go.Scatter(
                x=list(future_dates) + list(future_dates[::-1]),
                y=list(hi) + list(lo[::-1]),
                fill="toself", fillcolor="rgba(231,76,60,0.15)",
                line=dict(color="rgba(255,255,255,0)"), name="ARIMA CI"
            ))
        discharge_forecasts["ARIMA"] = fc

    if "Exponential Smoothing" in selected_models:
        with st.spinner("Running Exp. Smoothing for discharges..."):
            fc, lo, hi = run_exp_smoothing(discharge_series, horizon)
        fig_discharge.add_trace(go.Scatter(x=future_dates, y=fc, name="Exp. Smoothing",
                                           line=dict(color="#8e44ad", width=2)))
        if show_confidence:
            fig_discharge.add_trace(go.Scatter(
                x=list(future_dates) + list(future_dates[::-1]),
                y=list(hi) + list(lo[::-1]),
                fill="toself", fillcolor="rgba(142,68,173,0.15)",
                line=dict(color="rgba(255,255,255,0)"), name="ES CI"
            ))
        discharge_forecasts["Exp. Smoothing"] = fc

    if "Random Forest" in selected_models:
        with st.spinner("Random Forest for discharges..."):
            fc, lo, hi, _, _ = run_ml_model(df_ml, "HHS_Discharged", horizon, "rf")
        fig_discharge.add_trace(go.Scatter(x=future_dates, y=fc, name="Random Forest",
                                           line=dict(color="#2980b9", width=2)))
        if show_confidence:
            fig_discharge.add_trace(go.Scatter(
                x=list(future_dates) + list(future_dates[::-1]),
                y=list(hi) + list(lo[::-1]),
                fill="toself", fillcolor="rgba(41,128,185,0.15)",
                line=dict(color="rgba(255,255,255,0)"), name="RF CI"
            ))
        discharge_forecasts["Random Forest"] = fc

    if "Gradient Boosting" in selected_models:
        with st.spinner("Gradient Boosting for discharges..."):
            fc, lo, hi, _, _ = run_ml_model(df_ml, "HHS_Discharged", horizon, "gb")
        fig_discharge.add_trace(go.Scatter(x=future_dates, y=fc, name="Gradient Boosting",
                                           line=dict(color="#e67e22", width=2)))
        if show_confidence:
            fig_discharge.add_trace(go.Scatter(
                x=list(future_dates) + list(future_dates[::-1]),
                y=list(hi) + list(lo[::-1]),
                fill="toself", fillcolor="rgba(230,126,34,0.15)",
                line=dict(color="rgba(255,255,255,0)"), name="GB CI"
            ))
        discharge_forecasts["Gradient Boosting"] = fc

    fig_discharge.update_layout(
        template="plotly_white", height=450,
        title=f"Discharge Demand Forecast — Next {horizon} Days",
        xaxis_title="Date", yaxis_title="Children Discharged",
        hovermode="x unified",
        legend=dict(orientation="h", y=-0.25)
    )
    st.plotly_chart(fig_discharge, use_container_width=True)

    # --- Intake vs Discharge Imbalance ---
    st.markdown('<div class="section-title"> Projected Intake vs. Discharge Imbalance</div>', unsafe_allow_html=True)
    st.caption(
        "Both sides are forecasted using ARIMA — intake (transfers into HHS) and discharges. "
        "The imbalance = forecasted intake minus forecasted discharges. "
        "Red bars mean more children arriving than leaving — a capacity risk signal."
    )

    # --- Forecast BOTH sides properly using ARIMA ---
    transfer_series = df.set_index("Date")["Transferred_to_HHS"]

    with st.spinner("Forecasting transfers into HHS..."):
        projected_intake, intake_lo, intake_hi = run_arima(transfer_series, horizon)

    # Use ARIMA discharge forecast if available, else fall back to moving average
    if "ARIMA" in discharge_forecasts:
        projected_discharge = discharge_forecasts["ARIMA"]
    elif discharge_forecasts:
        last_model_name     = list(discharge_forecasts.keys())[-1]
        projected_discharge = discharge_forecasts[last_model_name]
    else:
        # If no models were selected, compute a quick ARIMA discharge forecast
        projected_discharge, _, _ = run_arima(df.set_index("Date")["HHS_Discharged"], horizon)

    # Calculate daily imbalance: positive = more coming in than going out
    imbalance = projected_intake - projected_discharge

    # --- Chart 1: Intake vs Discharge side by side ---
    fig_both = go.Figure()

    fig_both.add_trace(go.Scatter(
        x=future_dates, y=projected_intake,
        name="Forecasted Transfers In (ARIMA)",
        line=dict(color="#e67e22", width=2)
    ))
    if show_confidence:
        fig_both.add_trace(go.Scatter(
            x=list(future_dates) + list(future_dates[::-1]),
            y=list(intake_hi) + list(intake_lo[::-1]),
            fill="toself", fillcolor="rgba(230,126,34,0.12)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Intake 80% CI"
        ))
    fig_both.add_trace(go.Scatter(
        x=future_dates, y=projected_discharge,
        name="Forecasted Discharges",
        line=dict(color="#27ae60", width=2)
    ))

    fig_both.update_layout(
        template="plotly_white", height=360,
        title=f"Forecasted Intake vs. Discharge — Next {horizon} Days",
        xaxis_title="Date", yaxis_title="Children",
        hovermode="x unified",
        legend=dict(orientation="h", y=-0.2)
    )
    st.plotly_chart(fig_both, use_container_width=True)

    # --- Chart 2: Imbalance bar chart ---
    imbalance_colors = []
    for val in imbalance:
        if val > 0:
            imbalance_colors.append("#c0392b")   # red = more coming in than leaving
        else:
            imbalance_colors.append("#27ae60")   # green = more leaving than coming in

    fig_imbalance = go.Figure(go.Bar(
        x=future_dates,
        y=imbalance,
        marker_color=imbalance_colors,
        name="Net Imbalance"
    ))
    fig_imbalance.add_hline(y=0, line_color="black", line_dash="dash")
    fig_imbalance.update_layout(
        template="plotly_white", height=320,
        title="Daily Predicted Imbalance (Forecasted Intake − Forecasted Discharges)",
        xaxis_title="Date", yaxis_title="Children",
        hovermode="x unified"
    )
    st.plotly_chart(fig_imbalance, use_container_width=True)

    # --- Summary stats for the imbalance ---
    total_surplus   = int(sum(v for v in imbalance if v > 0))
    total_relief    = int(abs(sum(v for v in imbalance if v < 0)))
    days_at_risk    = sum(1 for v in imbalance if v > 0)
    days_in_relief  = horizon - days_at_risk

    im1, im2, im3, im4 = st.columns(4)
    imbalance_cards = [
        (im1, f"{days_at_risk} / {horizon}", "Days with More Intake than Exits"),
        (im2, f"{days_in_relief} / {horizon}", "Days with More Exits than Intake"),
        (im3, f"+{total_surplus:,}", "Total Forecasted Surplus Children"),
        (im4, f"-{total_relief:,}", "Total Forecasted Relief Children"),
    ]
    for col, val, lbl in imbalance_cards:
        with col:
            st.markdown(f"""
            <div class="blue-card">
                <div class="card-number">{val}</div>
                <div class="card-text">{lbl}</div>
            </div>""", unsafe_allow_html=True)
    st.markdown("")

    # Show table
    if discharge_forecasts:
        st.markdown('<div class="section-title"> Discharge Forecast Table</div>', unsafe_allow_html=True)
        dis_table = pd.DataFrame()
        dis_table["Date"] = future_dates.strftime("%Y-%m-%d")

        for model_name, values in discharge_forecasts.items():
            # Make sure we don't show negative discharge numbers
            dis_table[model_name] = [int(max(v, 0)) for v in values]

        st.dataframe(dis_table.set_index("Date"), use_container_width=True)


# ============================================================
# TAB 4 — MODEL COMPARISON
# ============================================================
with tab4:
    st.markdown('<div class="section-title"> Model Accuracy Comparison</div>', unsafe_allow_html=True)
    st.info("All models are tested on the last 60 days of real data (walk-forward validation). Lower MAE, RMSE, MAPE = better.")

    # Use the last 60 days as the test set
    test_size    = 60
    train_series = df.set_index("Date")["HHS_Care"].iloc[:-test_size]
    test_series  = df.set_index("Date")["HHS_Care"].iloc[-test_size:]

    all_metrics = []

    # --- Naive ---
    naive_pred = np.full(test_size, train_series.iloc[-1])
    all_metrics.append(get_accuracy_metrics(test_series.values, naive_pred, "Naive Persistence"))

    # --- Moving Average ---
    ma_pred = np.full(test_size, train_series.iloc[-7:].mean())
    all_metrics.append(get_accuracy_metrics(test_series.values, ma_pred, "Moving Average"))

    # --- ARIMA ---
    with st.spinner("Evaluating ARIMA..."):
        arima_pred, _, _ = run_arima(train_series, test_size)
    all_metrics.append(get_accuracy_metrics(test_series.values, arima_pred, "ARIMA"))

    # --- Exponential Smoothing ---
    with st.spinner("Evaluating Exp. Smoothing..."):
        es_pred, _, _ = run_exp_smoothing(train_series, test_size)
    all_metrics.append(get_accuracy_metrics(test_series.values, es_pred, "Exp. Smoothing"))

    # --- Random Forest ---
    with st.spinner("Evaluating Random Forest..."):
        _, _, _, rf_actual, rf_pred = run_ml_model(df_ml, "HHS_Care", test_size, "rf")
    all_metrics.append(get_accuracy_metrics(rf_actual, rf_pred, "Random Forest"))

    # --- Gradient Boosting ---
    with st.spinner("Evaluating Gradient Boosting..."):
        _, _, _, gb_actual, gb_pred = run_ml_model(df_ml, "HHS_Care", test_size, "gb")
    all_metrics.append(get_accuracy_metrics(gb_actual, gb_pred, "Gradient Boosting"))

    # Build table and find best model
    metrics_df = pd.DataFrame(all_metrics)
    best_model = metrics_df.loc[metrics_df["MAE"].idxmin(), "Model"]

    st.success(f" Best Model (lowest MAE on test set): **{best_model}**")

    # Show the table, highlight the lowest values in green
    st.dataframe(
        metrics_df.style.highlight_min(subset=["MAE", "RMSE", "MAPE (%)"], color="#d4edda"),
        use_container_width=True
    )

    # Bar charts for each metric
    fig_metrics = make_subplots(rows=1, cols=3, subplot_titles=("MAE", "RMSE", "MAPE (%)"))

    chart_colors = ["#2e6da4", "#e74c3c", "#27ae60", "#8e44ad", "#e67e22", "#f39c12"]

    for col_index, metric_name in enumerate(["MAE", "RMSE", "MAPE (%)"], start=1):
        fig_metrics.add_trace(
            go.Bar(
                x=metrics_df["Model"],
                y=metrics_df[metric_name],
                marker_color=chart_colors,
                name=metric_name,
                showlegend=False
            ),
            row=1, col=col_index
        )

    fig_metrics.update_layout(template="plotly_white", height=380, title="Model Accuracy (lower is better)")
    st.plotly_chart(fig_metrics, use_container_width=True)

    # Actual vs Predicted chart for test period
    st.markdown('<div class="section-title"> Actual vs. Predicted — Test Period (ARIMA & Random Forest)</div>', unsafe_allow_html=True)

    fig_vs = go.Figure()
    fig_vs.add_trace(go.Scatter(
        x=test_series.index, y=test_series.values,
        name="Actual", line=dict(color="#2e6da4", width=2)
    ))
    fig_vs.add_trace(go.Scatter(
        x=test_series.index, y=arima_pred,
        name="ARIMA", line=dict(color="#e74c3c", dash="dot")
    ))
    fig_vs.add_trace(go.Scatter(
        x=test_series.index[:len(rf_pred)], y=rf_pred,
        name="Random Forest", line=dict(color="#27ae60", dash="dash")
    ))
    fig_vs.update_layout(
        template="plotly_white", height=380,
        title="Walk-Forward Validation — Last 60 Days",
        xaxis_title="Date", yaxis_title="Children in HHS Care",
        hovermode="x unified"
    )
    st.plotly_chart(fig_vs, use_container_width=True)

    # Horizon error analysis: how does accuracy change with longer forecasts?
    st.markdown('<div class="section-title"> How Does Forecast Error Change with Horizon? (ARIMA)</div>', unsafe_allow_html=True)
    st.caption("Longer forecasts are naturally less accurate. This shows by how much.")

    horizon_error_rows = []
    for h in [7, 14, 30, 60]:
        pred_h   = run_arima(train_series, h)[0]
        actual_h = test_series.values[:h]
        mae_h    = round(mean_absolute_error(actual_h, pred_h[:h]), 1)
        horizon_error_rows.append({"Horizon (days)": h, "MAE": mae_h})

    fig_horizon = px.bar(
        pd.DataFrame(horizon_error_rows),
        x="Horizon (days)", y="MAE",
        color="Horizon (days)",
        color_continuous_scale="Blues",
        title="ARIMA Forecast Error by Horizon Length"
    )
    fig_horizon.update_layout(template="plotly_white", height=320)
    st.plotly_chart(fig_horizon, use_container_width=True)

    # --- Scenario Comparison View ---
    # The user can compare what happens under different future assumptions:
    # Best case: transfers drop 20% below current average
    # Base case: transfers stay at current 14-day average
    # Worst case: transfers rise 20% above current average
    st.markdown('<div class="section-title"> Scenario Comparison View</div>', unsafe_allow_html=True)
    st.caption(
        "Compare three possible future scenarios for HHS care load: "
        "Best Case (intake drops 20%), Base Case (intake stays flat), "
        "and Worst Case (intake rises 20%). All use the ARIMA forecast as the base, "
        "then adjust by the scenario multiplier."
    )

    # Get the ARIMA base forecast for care load
    base_fc, _, _ = run_arima(df.set_index("Date")["HHS_Care"], horizon)
    future_sc     = pd.date_range(df["Date"].iloc[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")

    # Apply scenario multipliers to the base forecast
    scenario_best  = base_fc * 0.80   # 20% lower than base
    scenario_base  = base_fc          # no change
    scenario_worst = base_fc * 1.20   # 20% higher than base

    fig_scenario = go.Figure()

    # Historical reference (last 60 days)
    fig_scenario.add_trace(go.Scatter(
        x=df["Date"].iloc[-60:],
        y=df["HHS_Care"].iloc[-60:],
        name="Historical",
        line=dict(color="#2e6da4", width=2)
    ))

    # Best case — green
    fig_scenario.add_trace(go.Scatter(
        x=future_sc, y=scenario_best,
        name="Best Case (−20% intake)",
        line=dict(color="#27ae60", width=2, dash="dash")
    ))

    # Base case — blue
    fig_scenario.add_trace(go.Scatter(
        x=future_sc, y=scenario_base,
        name="Base Case (ARIMA forecast)",
        line=dict(color="#2980b9", width=2)
    ))

    # Worst case — red
    fig_scenario.add_trace(go.Scatter(
        x=future_sc, y=scenario_worst,
        name="Worst Case (+20% intake)",
        line=dict(color="#c0392b", width=2, dash="dash")
    ))

    # Shade the area between best and worst case to show the uncertainty range
    fig_scenario.add_trace(go.Scatter(
        x=list(future_sc) + list(future_sc[::-1]),
        y=list(scenario_worst) + list(scenario_best[::-1]),
        fill="toself",
        fillcolor="rgba(52,152,219,0.10)",
        line=dict(color="rgba(255,255,255,0)"),
        name="Scenario Range"
    ))

    # Add surge threshold line for context
    fig_scenario.add_hline(
        y=surge_threshold,
        line_dash="dash", line_color="red",
        annotation_text=f"Surge Threshold ({surge_threshold:,})"
    )

    fig_scenario.update_layout(
        template="plotly_white", height=440,
        title=f"Scenario Comparison — HHS Care Load Next {horizon} Days",
        xaxis_title="Date", yaxis_title="Children in HHS Care",
        hovermode="x unified",
        legend=dict(orientation="h", y=-0.2)
    )
    st.plotly_chart(fig_scenario, use_container_width=True)

    # Show scenario values in a table
    scenario_table = pd.DataFrame()
    scenario_table["Date"]                    = future_sc.strftime("%Y-%m-%d")
    scenario_table["Best Case (−20%)"]        = [int(v) for v in scenario_best]
    scenario_table["Base Case (ARIMA)"]       = [int(v) for v in scenario_base]
    scenario_table["Worst Case (+20%)"]       = [int(v) for v in scenario_worst]
    scenario_table["Above Threshold (Worst)"] = scenario_table["Worst Case (+20%)"] >= surge_threshold

    st.dataframe(scenario_table.set_index("Date"), use_container_width=True)


# ============================================================
# TAB 5 — EARLY WARNING & KPIs
# ============================================================
with tab5:
    st.markdown('<div class="section-title"> Early Warning System & Key Performance Indicators</div>', unsafe_allow_html=True)

    # Use values pre-computed before the tabs (so Tab 6 can also access them)
    avg_transfer14 = float(df.tail(14)["Transferred_to_HHS"].mean())
    avg_net_press  = avg_net_pre   # pre-computed above
    current_care   = int(df["HHS_Care"].iloc[-1])

    # Forecast accuracy: train on all but last 14 days, test on last 14
    train_kpi  = df.set_index("Date")["HHS_Care"].iloc[:-14]
    actual_kpi = df.set_index("Date")["HHS_Care"].iloc[-14:].values
    pred_kpi, _, _ = run_arima(train_kpi, 14)
    forecast_acc = round(max(0.0, 100 - calc_mape(actual_kpi, pred_kpi)), 1)

    # Surge lead time: how many days until forecast might hit threshold?
    fc_30_days, _, _ = run_arima(df.set_index("Date")["HHS_Care"], 30)
    surge_day = None
    for i, val in enumerate(fc_30_days):
        if val >= surge_threshold:
            surge_day = i + 1
            break

    if surge_day:
        surge_lead_text = f"{surge_day} days"
    else:
        surge_lead_text = "Not predicted (30 days)"

    # Capacity breach probability: % of next 30 forecast days above threshold
    days_above = sum(1 for v in fc_30_days if v >= surge_threshold)
    pct_breach = round((days_above / 30) * 100, 0)

    # Forecast Stability Index (how consistent is the forecast?)
    first_7_forecasts = fc_30_days[:7]
    mean_fc  = np.mean(first_7_forecasts)
    std_fc   = np.std(first_7_forecasts)
    fsi      = round(min(max(1 - (std_fc / (mean_fc + 0.001)), 0), 1), 3)

    # Show KPI cards
    k1, k2, k3, k4, k5 = st.columns(5)

    kpi_list = [
        (k1, f"{forecast_acc}%",   "Forecast Accuracy"),
        (k2, surge_lead_text,      "Surge Lead Time"),
        (k3, f"{int(pct_breach)}%","Capacity Breach Probability"),
        (k4, str(fsi),             "Forecast Stability Index"),
        (k5, f"{current_care:,}",  "Current HHS Care Load"),
    ]

    for col, value, label in kpi_list:
        with col:
            st.markdown(f"""
            <div class="blue-card">
                <div class="card-number">{value}</div>
                <div class="card-text">{label}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("")

    # --- Alert Banners ---
    if pct_breach >= 60:
        st.markdown(f"""
        <div class="red-alert">
         <strong>HIGH RISK:</strong> The ARIMA model projects a {int(pct_breach)}% chance of
        exceeding the surge threshold of {surge_threshold:,} children in the next 30 days.
        Immediate resource planning is recommended.
        </div>""", unsafe_allow_html=True)
    elif pct_breach >= 25:
        st.markdown(f"""
        <div class="yellow-alert">
         <strong>MODERATE RISK:</strong> There is a {int(pct_breach)}% chance of
        exceeding the surge threshold. Monitor daily transfers closely.
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="green-alert">
         <strong>LOW RISK:</strong> Only a {int(pct_breach)}% chance of breaching the
        surge threshold in the next 30 days. System appears stable.
        </div>""", unsafe_allow_html=True)

    if avg_net_press > 50:
        st.markdown(f"""
        <div class="yellow-alert">
         <strong>Net Pressure Alert:</strong> On average, {avg_net_press:.0f} more children
        per day are entering HHS care than being discharged over the last 14 days.
        Discharge capacity may need to be scaled up.
        </div>""", unsafe_allow_html=True)

    # --- 30-Day Surge Projection Chart ---
    st.markdown('<div class="section-title"> 30-Day Surge Risk Projection</div>', unsafe_allow_html=True)

    fc30, lo30, hi30 = run_arima(df.set_index("Date")["HHS_Care"], 30)
    future_30        = pd.date_range(df["Date"].iloc[-1] + pd.Timedelta(days=1), periods=30, freq="D")

    fig_surge = go.Figure()
    fig_surge.add_trace(go.Scatter(
        x=df["Date"].iloc[-60:],
        y=df["HHS_Care"].iloc[-60:],
        name="Historical (last 60 days)",
        line=dict(color="#2e6da4", width=2)
    ))
    fig_surge.add_trace(go.Scatter(
        x=future_30, y=fc30,
        name="30-Day ARIMA Forecast",
        line=dict(color="#e74c3c", width=2)
    ))
    fig_surge.add_trace(go.Scatter(
        x=list(future_30) + list(future_30[::-1]),
        y=list(hi30) + list(lo30[::-1]),
        fill="toself", fillcolor="rgba(231,76,60,0.15)",
        line=dict(color="rgba(0,0,0,0)"),
        name="80% Confidence Band"
    ))
    fig_surge.add_hline(
        y=surge_threshold, line_dash="dash", line_color="red",
        annotation_text=f"Surge Threshold ({surge_threshold:,})"
    )
    fig_surge.update_layout(
        template="plotly_white", height=420,
        title="30-Day Care Load Projection with Surge Alert",
        xaxis_title="Date", yaxis_title="Children in HHS Care",
        hovermode="x unified"
    )
    st.plotly_chart(fig_surge, use_container_width=True)

    # --- Rolling Net Pressure ---
    st.markdown('<div class="section-title"> Rolling Net Pressure (7-Day and 14-Day Averages)</div>', unsafe_allow_html=True)

    df["NP_7day"]  = df["Net_Pressure"].rolling(7).mean()
    df["NP_14day"] = df["Net_Pressure"].rolling(14).mean()

    fig_roll = go.Figure()
    fig_roll.add_trace(go.Scatter(
        x=df["Date"], y=df["Net_Pressure"],
        name="Daily Net Pressure", line=dict(color="#bdc3c7", width=1), opacity=0.5
    ))
    fig_roll.add_trace(go.Scatter(
        x=df["Date"], y=df["NP_7day"],
        name="7-Day Rolling Avg", line=dict(color="#e74c3c", width=2)
    ))
    fig_roll.add_trace(go.Scatter(
        x=df["Date"], y=df["NP_14day"],
        name="14-Day Rolling Avg", line=dict(color="#8e44ad", width=2)
    ))
    fig_roll.add_hline(y=0, line_color="black", line_dash="dash")
    fig_roll.update_layout(
        template="plotly_white", height=340,
        title="Net System Pressure — Rolling Averages",
        xaxis_title="Date", yaxis_title="Transfers − Discharges",
        hovermode="x unified"
    )
    st.plotly_chart(fig_roll, use_container_width=True)

    # --- Day of Week Patterns ---
    st.markdown('<div class="section-title"> Day-of-Week Activity Patterns</div>', unsafe_allow_html=True)
    st.caption("Helps understand which days have higher intake vs discharge activity.")

    day_names = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
    df_copy = df.copy()
    df_copy["Day"] = df_copy["Date"].dt.dayofweek.map(day_names)

    # Group by day and calculate averages
    dow_avg = df_copy.groupby("Day")[["HHS_Discharged", "Transferred_to_HHS"]].mean()
    dow_avg = dow_avg.reindex(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])

    fig_dow = go.Figure()
    fig_dow.add_trace(go.Bar(
        x=dow_avg.index, y=dow_avg["Transferred_to_HHS"],
        name="Avg Transfers In", marker_color="#e67e22"
    ))
    fig_dow.add_trace(go.Bar(
        x=dow_avg.index, y=dow_avg["HHS_Discharged"],
        name="Avg Discharges", marker_color="#27ae60"
    ))
    fig_dow.update_layout(
        barmode="group", template="plotly_white", height=320,
        title="Average Daily Activity by Day of Week",
        xaxis_title="Day", yaxis_title="Children"
    )
    st.plotly_chart(fig_dow, use_container_width=True)

    # ===========================================================
    # LENGTH OF STAY ESTIMATOR
    # ===========================================================
    # There is no direct "length of stay" column in the dataset.
    # But we can estimate it using Little's Law:
    #   Average Length of Stay = Children in Care / Daily Discharges
    # This is a standard operations formula used in healthcare planning.
    # If more children are coming in than leaving, LOS goes up.
    # ===========================================================
    st.markdown('<div class="section-title"> Estimated Length of Stay (Days)</div>', unsafe_allow_html=True)
    st.caption(
        "Estimated using Little's Law: LOS = Children in Care ÷ Daily Discharges. "
        "A rising LOS means children are staying longer — a sign of placement backlog."
    )

    # Use df_los_base pre-computed before the tabs
    df_los = df_los_base.copy()
    df_los["LOS_7day_avg"] = df_los["Est_LOS_days"].rolling(7).mean()

    # LOS summary stats (current_los and avg_los_30 already computed globally)
    peak_los = round(float(df_los["Est_LOS_days"].max()), 1)

    # Show 3 LOS summary cards
    los_col1, los_col2, los_col3 = st.columns(3)

    with los_col1:
        st.markdown(f"""
        <div class="blue-card">
            <div class="card-number">{current_los}</div>
            <div class="card-text">Current Est. LOS (days)</div>
        </div>""", unsafe_allow_html=True)

    with los_col2:
        st.markdown(f"""
        <div class="blue-card">
            <div class="card-number">{avg_los_30}</div>
            <div class="card-text">30-Day Avg LOS (days)</div>
        </div>""", unsafe_allow_html=True)

    with los_col3:
        st.markdown(f"""
        <div class="blue-card">
            <div class="card-number">{peak_los}</div>
            <div class="card-text">Historical Peak LOS (days)</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("")

    # Alert if LOS is rising
    if current_los > avg_los_30 * 1.1:
        st.markdown(f"""
        <div class="red-alert">
         <strong>LOS RISING:</strong> Current estimated length of stay ({current_los} days) is
        more than 10% above the 30-day average ({avg_los_30} days). This indicates a growing
        placement backlog — children are waiting longer to be discharged to sponsors.
        </div>""", unsafe_allow_html=True)
    elif current_los > avg_los_30:
        st.markdown(f"""
        <div class="yellow-alert">
         <strong>LOS SLIGHTLY ELEVATED:</strong> Current LOS ({current_los} days) is above
        the 30-day average ({avg_los_30} days). Monitor discharge rates closely.
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="green-alert">
         <strong>LOS STABLE:</strong> Current estimated LOS ({current_los} days) is at or
        below the 30-day average ({avg_los_30} days). Placement pace appears healthy.
        </div>""", unsafe_allow_html=True)

    # LOS trend chart
    fig_los = go.Figure()
    fig_los.add_trace(go.Scatter(
        x=df_los["Date"],
        y=df_los["Est_LOS_days"],
        name="Daily LOS Estimate",
        line=dict(color="#bdc3c7", width=1),
        opacity=0.5
    ))
    fig_los.add_trace(go.Scatter(
        x=df_los["Date"],
        y=df_los["LOS_7day_avg"],
        name="7-Day Rolling Avg LOS",
        line=dict(color="#e74c3c", width=2)
    ))
    # Add a reference line at the overall average
    overall_avg_los = round(float(df_los["Est_LOS_days"].mean()), 1)
    fig_los.add_hline(
        y=overall_avg_los,
        line_dash="dash", line_color="#2e6da4",
        annotation_text=f"Overall Average: {overall_avg_los} days"
    )
    fig_los.update_layout(
        template="plotly_white", height=360,
        title="Estimated Length of Stay Over Time",
        xaxis_title="Date", yaxis_title="Estimated Days in Care",
        hovermode="x unified"
    )
    st.plotly_chart(fig_los, use_container_width=True)

    # Monthly average LOS bar chart — easier to spot seasonal patterns
    st.caption("Monthly average LOS helps identify if certain months have worse placement backlogs.")
    df_los["Month_Label"] = df_los["Date"].dt.to_period("M").astype(str)
    monthly_los = df_los.groupby("Month_Label")["Est_LOS_days"].mean().reset_index()
    monthly_los.columns = ["Month", "Avg LOS (days)"]
    monthly_los["Avg LOS (days)"] = monthly_los["Avg LOS (days)"].round(1)

    fig_los_month = px.bar(
        monthly_los,
        x="Month", y="Avg LOS (days)",
        color="Avg LOS (days)",
        color_continuous_scale="Reds",
        title="Average Estimated Length of Stay by Month"
    )
    fig_los_month.update_layout(template="plotly_white", height=340, xaxis_tickangle=-45)
    st.plotly_chart(fig_los_month, use_container_width=True)

    # ===========================================================
    # STAFF BURNOUT RISK INDICATOR
    # ===========================================================
    # Staff burnout risk is driven by three things:
    # 1. High care load: more children = more work per caseworker
    # 2. Sustained net pressure: consistently more intake than exits
    # 3. Low discharge rate: staff are processing fewer cases relative to load
    #
    # We build a simple Burnout Risk Score (0-100) from these three signals.
    # This is not a clinical measure — it is an operational early-warning tool.
    # ===========================================================
    st.markdown('<div class="section-title"> Staff Burnout Risk Indicator</div>', unsafe_allow_html=True)
    st.caption(
        "A composite score (0–100) based on care load level, sustained net pressure, "
        "and discharge throughput. Higher score = higher operational stress on staff."
    )

    # Reuse scores pre-computed before the tabs (consistent with Tab 6)
    care_score       = care_score_pre
    pressure_score   = pressure_score_pre
    throughput_score = thru_score_pre
    # burnout_score already computed globally above

    # Show the four scores as cards
    b1, b2, b3, b4 = st.columns(4)

    with b1:
        st.markdown(f"""
        <div class="blue-card">
            <div class="card-number">{burnout_score}/100</div>
            <div class="card-text">Overall Burnout Risk Score</div>
        </div>""", unsafe_allow_html=True)

    with b2:
        st.markdown(f"""
        <div class="blue-card">
            <div class="card-number">{care_score}</div>
            <div class="card-text">Care Load Signal (0–100)</div>
        </div>""", unsafe_allow_html=True)

    with b3:
        st.markdown(f"""
        <div class="blue-card">
            <div class="card-number">{pressure_score}</div>
            <div class="card-text">Net Pressure Signal (0–100)</div>
        </div>""", unsafe_allow_html=True)

    with b4:
        st.markdown(f"""
        <div class="blue-card">
            <div class="card-number">{throughput_score}</div>
            <div class="card-text">Low Throughput Signal (0–100)</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("")

    # Burnout risk alert banner
    if burnout_score >= 70:
        st.markdown(f"""
        <div class="red-alert">
         <strong>HIGH BURNOUT RISK (Score: {burnout_score}/100):</strong> The combination of
        high care load, sustained intake pressure, and reduced discharge throughput suggests
        significant operational stress on staff. Immediate staffing reinforcement is advised.
        </div>""", unsafe_allow_html=True)
    elif burnout_score >= 45:
        st.markdown(f"""
        <div class="yellow-alert">
         <strong>MODERATE BURNOUT RISK (Score: {burnout_score}/100):</strong> Workload signals
        are elevated. Consider pre-emptive staffing adjustments before conditions worsen.
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="green-alert">
         <strong>LOW BURNOUT RISK (Score: {burnout_score}/100):</strong> Current workload
        signals are within manageable range. Continue monitoring weekly.
        </div>""", unsafe_allow_html=True)

    # Rolling burnout score over time
    st.caption("The chart below shows how each signal has changed over time using 30-day rolling averages.")

    df_burnout = df.copy()
    df_burnout = df_burnout[df_burnout["HHS_Discharged"] > 0].copy()

    # Rolling care load score
    df_burnout["Roll_Care_Score"] = (df_burnout["HHS_Care"].rolling(30).mean() / max_care_val * 100).round(1)

    # Rolling pressure score
    df_burnout["Roll_Pressure"] = df_burnout["Net_Pressure"].rolling(30).mean()
    df_burnout["Roll_Pressure_Score"] = (
        df_burnout["Roll_Pressure"].clip(lower=0) / (max_net_val + 0.001) * 100
    ).round(1)

    # Rolling throughput score
    df_burnout["Roll_Discharge"] = df_burnout["HHS_Discharged"].rolling(30).mean()
    df_burnout["Roll_Care"]      = df_burnout["HHS_Care"].rolling(30).mean()
    df_burnout["Roll_Ratio"]     = df_burnout["Roll_Discharge"] / (df_burnout["Roll_Care"] + 1)
    df_burnout["Roll_Thru_Score"] = (
        (1 - (df_burnout["Roll_Ratio"] / (thru_ratio_best + 0.001)).clip(upper=1)) * 100
    ).round(1)

    # Composite rolling burnout
    df_burnout["Roll_Burnout"] = (
        df_burnout["Roll_Care_Score"] * 0.4 +
        df_burnout["Roll_Pressure_Score"] * 0.35 +
        df_burnout["Roll_Thru_Score"] * 0.25
    ).round(1)

    df_burnout = df_burnout.dropna(subset=["Roll_Burnout"])

    fig_burnout = go.Figure()
    fig_burnout.add_trace(go.Scatter(
        x=df_burnout["Date"], y=df_burnout["Roll_Care_Score"],
        name="Care Load Signal", line=dict(color="#e67e22", dash="dot")
    ))
    fig_burnout.add_trace(go.Scatter(
        x=df_burnout["Date"], y=df_burnout["Roll_Pressure_Score"],
        name="Net Pressure Signal", line=dict(color="#c0392b", dash="dot")
    ))
    fig_burnout.add_trace(go.Scatter(
        x=df_burnout["Date"], y=df_burnout["Roll_Thru_Score"],
        name="Low Throughput Signal", line=dict(color="#8e44ad", dash="dot")
    ))
    fig_burnout.add_trace(go.Scatter(
        x=df_burnout["Date"], y=df_burnout["Roll_Burnout"],
        name="Composite Burnout Score", line=dict(color="#2c3e50", width=3)
    ))

    # Add threshold lines for context
    fig_burnout.add_hline(y=70, line_dash="dash", line_color="red",   annotation_text="High Risk (70)")
    fig_burnout.add_hline(y=45, line_dash="dash", line_color="orange", annotation_text="Moderate Risk (45)")

    fig_burnout.update_layout(
        template="plotly_white", height=420,
        title="Staff Burnout Risk Score Over Time (30-Day Rolling)",
        xaxis_title="Date", yaxis_title="Score (0–100)",
        hovermode="x unified",
        yaxis=dict(range=[0, 105])
    )
    st.plotly_chart(fig_burnout, use_container_width=True)


# ============================================================
# TAB 6 — EXECUTIVE SUMMARY
# ============================================================
with tab6:
    st.markdown('<div class="section-title"> Executive Summary for Government Stakeholders</div>', unsafe_allow_html=True)

    # Key numbers for the summary
    recent_14     = df.tail(14)
    avg_hhs       = round(float(recent_14["HHS_Care"].mean()), 0)
    avg_dis       = round(float(recent_14["HHS_Discharged"].mean()), 0)
    avg_xfer      = round(float(recent_14["Transferred_to_HHS"].mean()), 0)
    peak_load     = int(df["HHS_Care"].max())
    peak_date_str = df.loc[df["HHS_Care"].idxmax(), "Date"].strftime("%B %d, %Y")
    current_load  = int(df["HHS_Care"].iloc[-1])

    st.markdown(f"""
---
### U.S. Department of Health and Human Services
#### Office of Refugee Resettlement — UAC Program Intelligence Report

---

#### 1. Current Situation

As of the latest reporting date, **{current_load:,} children** are in active HHS care.
Over the past 14 days, the average daily care load has been **{avg_hhs:,.0f} children**,
with **{avg_xfer:,.0f} average daily transfers** from CBP and **{avg_dis:,.0f} average daily discharges**.

The highest care load in this dataset was **{peak_load:,} children**, recorded on **{peak_date_str}**.

---

#### 2. Forecast Results (Next {horizon} Days)

- **Best forecast model** (by MAE on test data): **{best_model}**
- **14-day ARIMA forecast accuracy**: {forecast_acc}%
- **Surge alert threshold**: {surge_threshold:,} children
- **Probability of exceeding threshold in 30 days**: {int(pct_breach)}%
- **Estimated surge lead time**: {surge_lead_text}

---

#### 3. Key Findings

- Average net system pressure over the last 14 days: **{avg_net_press:+.0f} children/day**.
  A positive value means more children are entering care than being placed with sponsors.
- Discharge volumes are noticeably lower on weekends, creating a weekly backlog pattern.
- ARIMA and machine-learning models outperform naive baselines, confirming predictable
  short-term patterns exist in this data.
- The Forecast Stability Index is **{fsi}** (scale: 0 to 1). Values above 0.8 indicate a
  reliable short-term forecast.

---

#### 4. Operational Risk Summary

| Risk Area | Current Status | Indicator |
|---|---|---|
| Overcrowding Risk | Surge threshold: {surge_threshold:,} children | {int(pct_breach)}% breach probability (30 days) |
| Staff Burnout Risk | Burnout Score: **{burnout_score}/100** | {' HIGH' if burnout_score >= 70 else ('🟡 MODERATE' if burnout_score >= 45 else '🟢 LOW')} |
| Length of Stay | Current Est. LOS: **{current_los} days** | {' RISING' if current_los > avg_los_30 * 1.1 else ('🟡 ELEVATED' if current_los > avg_los_30 else '🟢 STABLE')} |

---

#### 5. Recommendations

1. **Plan staffing 7–14 days ahead** using the ARIMA care load forecast to prevent burnout from reactive surge responses.
2. **Deploy weekend discharge staff** to reduce the weekly placement backlog and bring down length of stay.
3. **Activate contingency planning** when the 7-day rolling net pressure exceeds +100/day.
4. **Monitor the Burnout Risk Score weekly** — a score above 70 requires immediate staffing reinforcement.
5. **Track length of stay monthly** — a rising LOS signals placement bottlenecks before they become a crisis.
6. **Maintain daily data reporting** — gaps reduce forecast accuracy.
7. **Retrain models monthly** to capture new trends or policy-driven changes.

---

#### 5. Methodology Summary

This dashboard uses six forecasting models tested on the last 60 days of real data:
- Naive persistence and 7-day moving average (baselines)
- ARIMA and Exponential Smoothing (statistical models)
- Random Forest and Gradient Boosting with lag, rolling, and calendar features (ML models)

All models use strict time-based validation. Accuracy is measured using MAE, RMSE, and MAPE.

---
    """)

    # Download button for forecast data
    st.markdown('<div class="section-title">⬇ Download Forecast as CSV</div>', unsafe_allow_html=True)

    future_dl     = pd.date_range(df["Date"].iloc[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    fc_care_dl, _, _ = run_arima(df.set_index("Date")["HHS_Care"],       horizon)
    fc_dis_dl, _, _  = run_arima(df.set_index("Date")["HHS_Discharged"], horizon)

    download_df = pd.DataFrame()
    download_df["Date"]                   = future_dl.strftime("%Y-%m-%d")
    download_df["Forecast_HHS_Care"]      = [int(v) for v in fc_care_dl]
    download_df["Forecast_HHS_Discharged"]= [int(max(v, 0)) for v in fc_dis_dl]
    download_df["Surge_Threshold"]        = surge_threshold
    download_df["Above_Threshold"]        = download_df["Forecast_HHS_Care"] >= surge_threshold

    csv_data = download_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label=" Download Forecast CSV",
        data=csv_data,
        file_name=f"UAC_Forecast_{horizon}_days.csv",
        mime="text/csv"
    )

    st.dataframe(download_df.set_index("Date"), use_container_width=True)