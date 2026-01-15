import numpy as np

def average_weekly_sales(weekly_df):
    return round(weekly_df.mean(), 2)

def check_anomaly(weekly_df, week_value):
    mean = weekly_df.mean()
    std = weekly_df.std()
    threshold = mean + 3 * std
    return week_value > threshold, round(threshold, 2)

def forecast_next_weeks(weekly_df, n_weeks=4):
    history = weekly_df.copy()
    forecasts = []

    for _ in range(n_weeks):
        prediction = float(history.tail(4).mean())
        forecasts.append(round(prediction, 2))

        # extend history by one step (use a fake next week index)
        next_idx = history.index[-1] + (history.index[-1] - history.index[-2])
        history.loc[next_idx] = prediction

    return forecasts

