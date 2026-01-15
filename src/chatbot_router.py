import re
import pandas as pd

from src.analytics_engine import average_weekly_sales, forecast_next_weeks


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def detect_intent(user_text: str) -> str:
    """
    Very simple intent detection (rule-based).
    Later we can upgrade this (ML/LLM), but this is explainable and reliable.
    """
    t = _normalize(user_text)

    if any(k in t for k in ["forecast", "predict", "next", "future"]):
        return "forecast"

    if any(k in t for k in ["anomaly", "abnormal", "spike", "unusual", "outlier"]):
        return "anomaly"

    if any(k in t for k in ["average", "mean", "avg"]):
        return "average"

    if any(k in t for k in ["help", "what can you do", "commands"]):
        return "help"

    return "unknown"


def answer_question(user_text: str, weekly_df: pd.Series) -> str:
    """
    Returns a human-friendly response based on the detected intent.
    weekly_df should be a pandas Series indexed by week (datetime).
    """
    intent = detect_intent(user_text)

    if intent == "help":
        return (
            "I can help with:\n"
            "• Average weekly sales: 'What is the average weekly sales?'\n"
            "• Forecast: 'Forecast next 4 weeks'\n"
            "• Anomalies: 'What were the anomaly weeks?'"
        )

    if intent == "average":
        avg_val = average_weekly_sales(weekly_df)
        return f"Average weekly sales for this store-item series is **{avg_val} units/week**."

    if intent == "forecast":
        # default to 4 weeks unless user mentions another number
        match = re.search(r"next\s+(\d+)\s+week", _normalize(user_text))
        n_weeks = int(match.group(1)) if match else 4

        preds = forecast_next_weeks(weekly_df, n_weeks=n_weeks)
        preds_txt = ", ".join([str(x) for x in preds])
        return f"Rolling-mean forecast for the next **{n_weeks}** weeks: **[{preds_txt}]** units/week."

    if intent == "anomaly":
        # explain anomaly logic + show the anomalous weeks already computed in your notebook logic
        mean_val = float(weekly_df.mean())
        std_val = float(weekly_df.std())
        threshold = mean_val + 3 * std_val

        anomaly_weeks = weekly_df[weekly_df > threshold]
        if anomaly_weeks.empty:
            return (
                f"No anomaly weeks found using threshold mean + 3*std = **{threshold:.2f}**."
            )

        # format top anomalies
        lines = [f"- {idx.date()}: {float(val):.0f} units" for idx, val in anomaly_weeks.items()]
        anomalies_txt = "\n".join(lines)

        return (
            f"Anomaly threshold (mean + 3×std) is **{threshold:.2f} units/week**.\n"
            f"Detected anomaly weeks:\n{anomalies_txt}"
        )

    return (
        "I didn’t understand that yet. Try:\n"
        "• 'What is the average weekly sales?'\n"
        "• 'Forecast next 4 weeks'\n"
        "• 'Show anomaly weeks'"
    )
