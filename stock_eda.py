"""
📊 Stock Market EDA Dashboard
Author: Sanjay M S

Features:
- Interactive EDA for any stock (NSE/BSE/NASDAQ/etc.)
- Real-time Yahoo Finance data
- Visual insights: price trends, returns, volatility, drawdowns, PCA
- Clean UI with Streamlit
"""

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA

# ----------------------------------------------------------
# PAGE CONFIGURATION
# ----------------------------------------------------------
st.set_page_config(page_title="📊 Stock Market EDA", layout="wide", page_icon="📈")

st.title("📊 Stock Market Exploratory Data Analysis (EDA)")
st.write("Analyze price movements, volatility, and seasonal patterns for any stock symbol worldwide.")

# ----------------------------------------------------------
# SIDEBAR – USER INPUT
# ----------------------------------------------------------
st.sidebar.header("Configuration")

user_input = st.sidebar.text_input("Enter stock symbol (e.g., INFY.NS, RELIANCE.NS, AAPL, TSLA):", value="RELIANCE.NS")
period = st.sidebar.selectbox("Select data period:", ["6mo", "1y", "2y", "5y", "10y", "max"], index=2)
interval = st.sidebar.selectbox("Select data interval:", ["1d", "1wk", "1mo"], index=0)

st.sidebar.info("💡 Try: INFY.NS, TCS.NS, HDFCBANK.NS, AAPL, TSLA, AMZN")

# ----------------------------------------------------------
# FETCH DATA
# ----------------------------------------------------------
try:
    data = yf.download(user_input, period=period, interval=interval, auto_adjust=True, progress=False)
except Exception as e:
    st.error(f"❌ Error fetching data: {e}")
    st.stop()

if data.empty:
    st.warning("⚠️ No data found. Please check the stock symbol.")
    st.stop()

# Fix multi-index column issue (some Yahoo data returns MultiIndex)
if isinstance(data.columns, pd.MultiIndex):
    data.columns = [col[0] for col in data.columns]

# ----------------------------------------------------------
# FEATURE ENGINEERING
# ----------------------------------------------------------
data["Return"] = data["Close"].pct_change()
data["MA5"] = data["Close"].rolling(5).mean()
data["MA20"] = data["Close"].rolling(20).mean()
data = data.dropna()

# ----------------------------------------------------------
# SUMMARY METRICS
# ----------------------------------------------------------
st.subheader(f"Summary for {user_input}")

latest_price = float(data["Close"].iloc[-1])
col1, col2, col3 = st.columns(3)
col1.metric("Latest Price", f"{latest_price:.2f}")
col2.metric("Avg Annual Return", f"{data['Return'].mean() * 252 * 100:.2f}%")
col3.metric("Volatility (Ann.)", f"{data['Return'].std() * np.sqrt(252) * 100:.2f}%")

# ----------------------------------------------------------
# PRICE TREND
# ----------------------------------------------------------
st.subheader("📈 Price Trend with Moving Averages")

fig = go.Figure()
fig.add_trace(go.Scatter(x=data.index, y=data["Close"], mode="lines", name="Close Price"))
fig.add_trace(go.Scatter(x=data.index, y=data["MA5"], mode="lines", name="MA5"))
fig.add_trace(go.Scatter(x=data.index, y=data["MA20"], mode="lines", name="MA20"))
fig.update_layout(
    title=f"{user_input} – Price & Moving Averages",
    xaxis_title="Date",
    yaxis_title="Price",
    template="plotly_dark"
)
st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------
# RETURNS DISTRIBUTION
# ----------------------------------------------------------
st.subheader("📊 Returns Distribution")

fig = px.histogram(
    data_frame=data.reset_index(),
    x="Return",
    nbins=60,
    title="Daily Returns Distribution",
    template="plotly_dark",
    color_discrete_sequence=["#00CC96"]
)
st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------
# ROLLING VOLATILITY
# ----------------------------------------------------------
st.subheader("📉 Rolling Volatility (21-day)")

rolling_vol = data["Return"].rolling(21).std() * np.sqrt(252)
fig = px.line(
    x=data.index,
    y=rolling_vol,
    labels={"x": "Date", "y": "Volatility"},
    title="21-Day Rolling Volatility",
    template="plotly_dark",
    color_discrete_sequence=["#FF6F61"]
)
st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------
# SEASONALITY INSIGHTS
# ----------------------------------------------------------
st.subheader("📅 Seasonality Insights")

data["Weekday"] = data.index.day_name()
data["Month"] = data.index.month_name()

# Weekday returns
weekday_ret = data.groupby("Weekday")["Return"].mean().reindex(
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
)
fig = px.bar(
    weekday_ret,
    x=weekday_ret.index,
    y=weekday_ret.values,
    title="Average Return by Weekday",
    template="plotly_dark",
    color_discrete_sequence=["#636EFA"]
)
st.plotly_chart(fig, use_container_width=True)

# Monthly returns
month_ret = data.groupby("Month")["Return"].mean().reindex(
    ["January", "February", "March", "April", "May", "June",
     "July", "August", "September", "October", "November", "December"]
)
fig = px.bar(
    month_ret,
    x=month_ret.index,
    y=month_ret.values,
    title="Average Return by Month",
    template="plotly_dark",
    color_discrete_sequence=["#AB63FA"]
)
st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------
# CUMULATIVE RETURNS & DRAWDOWNS
# ----------------------------------------------------------
st.subheader("📉 Cumulative Returns & Drawdowns")

cum_return = (1 + data["Return"]).cumprod()
roll_max = cum_return.cummax()
drawdown = (cum_return - roll_max) / roll_max

fig = go.Figure()
fig.add_trace(go.Scatter(x=cum_return.index, y=cum_return, mode="lines", name="Cumulative Return"))
fig.add_trace(go.Scatter(x=drawdown.index, y=drawdown, mode="lines", name="Drawdown"))
fig.update_layout(title="Cumulative Return & Drawdowns", template="plotly_dark")
st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------
# PCA MARKET STRUCTURE (FIXED)
# ----------------------------------------------------------
st.subheader("🧮 PCA Market Structure (Sample Portfolio)")

st.caption("Shows how top Indian and US stocks move together using Principal Component Analysis (PCA).")

tickers = ["INFY.NS", "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "AAPL", "TSLA", "MSFT", "AMZN"]
prices_multi = yf.download(tickers, period="1y", interval="1d", auto_adjust=True, progress=False)["Close"]

# Drop empty or bad columns
prices_multi = prices_multi.dropna(axis=1, how="all")

if prices_multi.empty:
    st.warning("⚠️ No data available for PCA analysis.")
else:
    returns_multi = prices_multi.pct_change().dropna()

    # Proceed only if we have valid rows
    if len(returns_multi) > 0:
        pca = PCA(n_components=2)
        proj = pca.fit_transform(returns_multi.T)  # transpose to make each stock a sample

        pca_df = pd.DataFrame({
            "Ticker": returns_multi.columns,
            "PC1": proj[:, 0],
            "PC2": proj[:, 1]
        })

        fig = px.scatter(
            pca_df,
            x="PC1",
            y="PC2",
            text="Ticker",
            color="PC1",
            color_continuous_scale="Plasma",
            title="PCA Projection of Stock Relationships",
            template="plotly_dark"
        )
        fig.update_traces(textposition='top center')
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("⚠️ Not enough valid data points for PCA computation.")

# ----------------------------------------------------------
# RAW DATA PREVIEW
# ----------------------------------------------------------
st.subheader("📋 Raw Data Preview")
st.dataframe(data.tail(10), use_container_width=True)

# ----------------------------------------------------------
# INSIGHTS
# ----------------------------------------------------------
st.markdown("---")
st.subheader("💡 Key Insights")
st.write("""
- **Volatility spikes** highlight market stress periods.  
- **Moving averages** show momentum and mean-reversion trends.  
- **Drawdowns** indicate worst-case loss periods.  
- **Seasonality** reveals recurring behavioral patterns.  
- **PCA** uncovers relationships between global stocks.  
""")

st.success("✅ Analysis complete — try other tickers or time periods!")
