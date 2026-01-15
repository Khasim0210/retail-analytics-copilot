import sys
from pathlib import Path

import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

# ---- Make src importable ----
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.chatbot_router import answer_question


# ---- Helpers ----
@st.cache_data
def load_weekly_series(store_nbr: int = 1, item_nbr: int = 103520) -> pd.Series:
    """
    Loads df2016_train.parquet and returns weekly units sold (Series),
    filling missing days with 0 before weekly aggregation.
    """
    df_path = PROJECT_ROOT / "data" / "df2016_train.parquet"
    df = pd.read_parquet(df_path, columns=["date", "store_nbr", "item_nbr", "unit_sales", "onpromotion"])

    # Filter store/item
    df = df[(df["store_nbr"] == store_nbr) & (df["item_nbr"] == item_nbr)].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    # Convert log sales back to actual units
    df["actual_unit_sales"] = np.expm1(df["unit_sales"])

    # Create continuous daily index
    full_dates = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    ts = df.set_index("date").reindex(full_dates)

    ts["actual_unit_sales"] = ts["actual_unit_sales"].fillna(0)
    ts["onpromotion"] = ts["onpromotion"].fillna(False)

    # Weekly aggregation (sum)
    weekly = ts["actual_unit_sales"].resample("W").sum()
    weekly.name = "weekly_sales"
    return weekly


def plot_weekly(weekly: pd.Series):
    fig = plt.figure(figsize=(10, 3))
    plt.plot(weekly.index, weekly.values)
    plt.title("Weekly Sales Trend")
    plt.xlabel("Date")
    plt.ylabel("Units/week")
    st.pyplot(fig)


def plot_anomalies(weekly: pd.Series):
    mean_val = float(weekly.mean())
    std_val = float(weekly.std())
    threshold = mean_val + 3 * std_val
    anomalies = weekly[weekly > threshold]

    fig = plt.figure(figsize=(10, 3))
    plt.plot(weekly.index, weekly.values, label="Weekly Sales")
    plt.scatter(anomalies.index, anomalies.values, s=60, label="Anomalies")
    plt.axhline(threshold, linestyle="--", label=f"Threshold = {threshold:.2f}")
    plt.legend()
    plt.title("Anomaly Detection (mean + 3×std)")
    plt.xlabel("Date")
    plt.ylabel("Units/week")
    st.pyplot(fig)


# ---- App UI ----
st.set_page_config(page_title="Retail Analytics Copilot", layout="wide")
st.title("🛒 Retail Analytics Copilot")
st.caption("Ask questions about weekly sales, forecasting, and anomalies (Store × Item).")

with st.sidebar:
    st.header("Data selection")
    store_nbr = st.number_input("Store number", min_value=1, value=1, step=1)
    item_nbr = st.number_input("Item number", min_value=1, value=103520, step=1)

    st.markdown("---")
    st.subheader("Example questions")
    st.write("• What is the average weekly sales?")
    st.write("• Forecast next 4 weeks")
    st.write("• Show anomaly weeks")

weekly_df = load_weekly_series(store_nbr=int(store_nbr), item_nbr=int(item_nbr))

col1, col2 = st.columns([1, 1])
with col1:
    st.subheader("Weekly Trend")
    plot_weekly(weekly_df)

with col2:
    st.subheader("Anomalies")
    plot_anomalies(weekly_df)

st.markdown("---")
st.subheader("Chat")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

user_text = st.text_input("Type your question and press Enter:")

if user_text:
    response = answer_question(user_text, weekly_df)
    st.session_state.chat_history.append(("You", user_text))
    st.session_state.chat_history.append(("Copilot", response))

for speaker, msg in st.session_state.chat_history[-12:]:
    if speaker == "You":
        st.markdown(f"**You:** {msg}")
    else:
        st.markdown(f"**Copilot:** {msg}")
