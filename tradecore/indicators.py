from __future__ import annotations

import numpy as np
import pandas as pd


def compute_u_series(df: pd.DataFrame, span: int) -> pd.Series:
    h = df["high"]
    l = df["low"]
    x = np.log(h / l)
    xsq = x.pow(2)
    v = xsq.ewm(span=span, adjust=False).mean()
    sigma = np.sqrt(v)
    return pd.Series(np.log(np.maximum(sigma.to_numpy(), 1e-12)), index=df.index)


def compute_acceleration_series(df: pd.DataFrame, span: int) -> pd.Series:
    u_series = compute_u_series(df, span=span)
    return u_series.diff().diff()


def compute_adx(df: pd.DataFrame, period: int) -> pd.Series:
    high = df["high"]
    low = df["low"]
    close = df["close"]

    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=df.index,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=df.index,
    )

    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)

    tr_smooth = tr.ewm(alpha=1 / period, adjust=False).mean()
    plus_dm_smooth = plus_dm.ewm(alpha=1 / period, adjust=False).mean()
    minus_dm_smooth = minus_dm.ewm(alpha=1 / period, adjust=False).mean()

    plus_di = 100 * (plus_dm_smooth / tr_smooth.replace(0, np.nan))
    minus_di = 100 * (minus_dm_smooth / tr_smooth.replace(0, np.nan))
    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(0.0)
    return dx.ewm(alpha=1 / period, adjust=False).mean()
