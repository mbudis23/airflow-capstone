# dags/capstone_mlops/dependencies/feature_engineering.py
import pandas as pd
import numpy as np

def add_temporal_features(df: pd.DataFrame, lags: int = 3, window: int = 3) -> pd.DataFrame:
    df = df.sort_values(by=["cow_id", "time_generated"]).reset_index(drop=True)

    # Fitur lag
    for i in range(1, lags + 1):
        df[f"eat_speed_lag_{i}"] = df.groupby("cow_id")["eat_speed"].shift(i)
        df[f"temperature_lag_{i}"] = df.groupby("cow_id")["temperature"].shift(i)

    # Moving average, std, dan min/max
    df["eat_speed_ma"] = df.groupby("cow_id")["eat_speed"].transform(lambda x: x.rolling(window, min_periods=1).mean())
    df["temperature_ma"] = df.groupby("cow_id")["temperature"].transform(lambda x: x.rolling(window, min_periods=1).mean())
    df["eat_speed_std"] = df.groupby("cow_id")["eat_speed"].transform(lambda x: x.rolling(window, min_periods=1).std())
    df["temperature_std"] = df.groupby("cow_id")["temperature"].transform(lambda x: x.rolling(window, min_periods=1).std())
    df["eat_speed_min"] = df.groupby("cow_id")["eat_speed"].transform(lambda x: x.rolling(window, min_periods=1).min())
    df["eat_speed_max"] = df.groupby("cow_id")["eat_speed"].transform(lambda x: x.rolling(window, min_periods=1).max())
    df["temperature_min"] = df.groupby("cow_id")["temperature"].transform(lambda x: x.rolling(window, min_periods=1).min())
    df["temperature_max"] = df.groupby("cow_id")["temperature"].transform(lambda x: x.rolling(window, min_periods=1).max())

    # Perubahan antar waktu (delta)
    df["eat_speed_diff"] = df.groupby("cow_id")["eat_speed"].diff()
    df["temperature_diff"] = df.groupby("cow_id")["temperature"].diff()

    # Fitur interaksi antara kecepatan makan & suhu
    df["eat_temp_ratio"] = df["eat_speed"] / (df["temperature"] + 1e-6)
    df["eat_temp_product"] = df["eat_speed"] * df["temperature"]

    # Fitur tren (selisih moving average)
    df["eat_speed_trend"] = df.groupby("cow_id")["eat_speed_ma"].diff()
    df["temperature_trend"] = df.groupby("cow_id")["temperature_ma"].diff()

    # Fitur waktu (hour, day, weekday, sin/cos untuk periodicitas)
    df["hour"] = pd.to_datetime(df["time_generated"]).dt.hour
    df["day"] = pd.to_datetime(df["time_generated"]).dt.day
    df["weekday"] = pd.to_datetime(df["time_generated"]).dt.weekday
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    df = df.dropna().reset_index(drop=True)
    return df
