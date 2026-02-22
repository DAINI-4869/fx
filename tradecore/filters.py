from __future__ import annotations

import numpy as np
import pandas as pd

from .config import RegimeFilterConfig, SignalConfig, TrendDirectionConfig
from .indicators import compute_u_series


def apply_regime_filter(
    df: pd.DataFrame,
    long_signal: pd.Series,
    short_signal: pd.Series,
    signal_cfg: SignalConfig,
    regime_cfg: RegimeFilterConfig,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    if regime_cfg.mode == "none":
        ok = pd.Series(True, index=df.index)
        return long_signal, short_signal, ok

    u_series = compute_u_series(df, span=signal_cfg.span)
    u_low_q = u_series.rolling(
        regime_cfg.u_window,
        min_periods=regime_cfg.u_min_periods,
    ).quantile(regime_cfg.u_compress_quantile)
    compress_now = (u_series <= u_low_q).fillna(False)

    if regime_cfg.mode == "u-compress":
        compress_ratio_recent = (
            compress_now.shift(1)
            .rolling(regime_cfg.u_compress_lookback, min_periods=1)
            .mean()
        )
        regime_ok = (compress_ratio_recent >= regime_cfg.u_compress_min_ratio).fillna(False)
        return (long_signal & regime_ok), (short_signal & regime_ok), regime_ok

    if regime_cfg.mode == "u-breakout":
        just_left_compress = (~compress_now) & compress_now.shift(1).fillna(False)
        regime_ok = (
            just_left_compress.shift(1)
            .rolling(regime_cfg.u_breakout_window, min_periods=1)
            .max()
            .fillna(False)
            .astype(bool)
        )
        return (long_signal & regime_ok), (short_signal & regime_ok), regime_ok

    raise ValueError(f"Unsupported regime filter mode: {regime_cfg.mode}")


def apply_trend_direction_filter(
    df: pd.DataFrame,
    long_signal: pd.Series,
    short_signal: pd.Series,
    trend_cfg: TrendDirectionConfig,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    if trend_cfg.mode == "none":
        allowed = pd.Series(True, index=df.index)
        return long_signal, short_signal, allowed

    close = df["close"]
    high = df["high"]
    low = df["low"]
    ma = close.rolling(trend_cfg.ma_window, min_periods=trend_cfg.ma_window).mean()
    slope = ma.diff()

    if trend_cfg.slope_eps_mode == "fixed":
        eps_series = pd.Series(trend_cfg.slope_eps, index=df.index)
    elif trend_cfg.slope_eps_mode == "sigma":
        sigma = close.diff().rolling(
            trend_cfg.slope_eps_window,
            min_periods=trend_cfg.slope_eps_window,
        ).std()
        eps_series = trend_cfg.slope_eps_k * sigma
    elif trend_cfg.slope_eps_mode == "atr":
        prev_close = close.shift(1)
        tr = pd.concat(
            [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
            axis=1,
        ).max(axis=1)
        atr = tr.rolling(trend_cfg.atr_period, min_periods=trend_cfg.atr_period).mean()
        eps_series = trend_cfg.slope_eps_k * atr
    else:
        raise ValueError(f"Unsupported slope eps mode: {trend_cfg.slope_eps_mode}")

    eps_series = eps_series.fillna(np.inf)

    if trend_cfg.mode == "price-ma":
        upper = ma * (1.0 + trend_cfg.neutral_band)
        lower = ma * (1.0 - trend_cfg.neutral_band)
        trend_up = close > upper
        trend_down = close < lower
    elif trend_cfg.mode == "ma-slope":
        trend_up = slope > eps_series
        trend_down = slope < -eps_series
    elif trend_cfg.mode == "ma-slope-band":
        upper = ma * (1.0 + trend_cfg.neutral_band)
        lower = ma * (1.0 - trend_cfg.neutral_band)
        trend_up = (slope > eps_series) & (close > upper)
        trend_down = (slope < -eps_series) & (close < lower)
    else:
        raise ValueError(f"Unsupported trend filter mode: {trend_cfg.mode}")

    trend_up = trend_up.fillna(False)
    trend_down = trend_down.fillna(False)
    filtered_long = (long_signal & trend_up).fillna(False)
    filtered_short = (short_signal & trend_down).fillna(False)
    allowed = (trend_up | trend_down).fillna(False)
    return filtered_long, filtered_short, allowed
