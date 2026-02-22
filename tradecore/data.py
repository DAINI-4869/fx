from __future__ import annotations

import pandas as pd


def load_ohlc(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"])
    df = df.sort_values("timestamp_utc").set_index("timestamp_utc")
    return df.astype(float)
