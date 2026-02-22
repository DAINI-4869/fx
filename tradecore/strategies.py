from __future__ import annotations

import numpy as np
import pandas as pd

from .config import MaCrossConfig, SignalConfig


def build_vol_stall_signals(df: pd.DataFrame, cfg: SignalConfig) -> tuple[pd.Series, pd.Series]:
    o = df["open"]
    h = df["high"]
    l = df["low"]
    c = df["close"]

    x = np.log(h / l)
    xsq = x.pow(2)
    v = xsq.ewm(span=cfg.span, adjust=False).mean()
    sigma = np.sqrt(v)

    u_series = pd.Series(np.log(np.maximum(sigma.to_numpy(), 1e-12)), index=df.index)
    a = u_series.diff().diff()

    u_q = u_series.rolling(cfg.qwin, min_periods=cfg.min_periods).quantile(cfg.quantile)
    overheat = u_series >= u_q

    rng = (h - l).replace(0, np.nan)
    body_ratio = (c - o).abs() / rng
    close_pos = (c - l) / rng

    stall = a < 0
    not_wick = body_ratio >= cfg.min_body_ratio

    long_signal = overheat & stall & not_wick & (close_pos <= cfg.long_close_pos_max)
    short_signal = overheat & stall & not_wick & (close_pos >= cfg.short_close_pos_min)
    return long_signal.fillna(False), short_signal.fillna(False)


def build_ma_cross_signals(df: pd.DataFrame, cfg: MaCrossConfig) -> tuple[pd.Series, pd.Series]:
    close = df["close"]
    fast = close.rolling(cfg.fast_window, min_periods=cfg.fast_window).mean()
    slow = close.rolling(cfg.slow_window, min_periods=cfg.slow_window).mean()
    gap = fast - slow

    long_signal = (gap > cfg.min_gap) & (gap.shift(1) <= cfg.min_gap)
    short_signal = (gap < -cfg.min_gap) & (gap.shift(1) >= -cfg.min_gap)
    return long_signal.fillna(False), short_signal.fillna(False)
