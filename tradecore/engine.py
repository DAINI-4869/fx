from __future__ import annotations

import numpy as np
import pandas as pd

from .config import AdaptiveAdxConfig, BacktestConfig, LossBrakeConfig, ReaccelExitConfig


def run_backtest(
    df: pd.DataFrame,
    long_signal: pd.Series,
    short_signal: pd.Series,
    cfg: BacktestConfig,
    adaptive_adx_cfg: AdaptiveAdxConfig,
    loss_brake_cfg: LossBrakeConfig,
    reaccel_exit_cfg: ReaccelExitConfig,
    adx_series: pd.Series | None,
    accel_series: pd.Series | None,
) -> pd.DataFrame:
    o = df["open"]
    h = df["high"]
    l = df["low"]
    c = df["close"]

    position = 0
    entry = np.nan
    sl = np.nan
    tp = np.nan
    position_size = 1.0
    tp_pips_used = cfg.tp_pips
    adx_at_entry = np.nan
    entry_time = None
    side = ""
    consecutive_losses = 0
    entry_cooldown_remaining = 0
    reaccel_streak = 0
    trade_rows: list[dict[str, float | str | pd.Timestamp]] = []

    for i in range(len(df) - 1):
        if position == 0:
            signal_present = bool(long_signal.iloc[i] or short_signal.iloc[i])
            if loss_brake_cfg.enabled and entry_cooldown_remaining > 0 and signal_present:
                entry_cooldown_remaining -= 1
                continue

            adx_now = float(adx_series.iloc[i]) if adx_series is not None else np.nan
            position_size = 1.0
            tp_pips_used = cfg.tp_pips
            if adaptive_adx_cfg.enabled and not np.isnan(adx_now):
                if adx_now < adaptive_adx_cfg.adx_low_th:
                    position_size = adaptive_adx_cfg.low_adx_size
                if adx_now > adaptive_adx_cfg.adx_high_th:
                    tp_pips_used = cfg.tp_pips * adaptive_adx_cfg.high_adx_tp_boost

            if long_signal.iloc[i]:
                position = 1
                entry = o.iloc[i + 1] + cfg.spread / 2
                sl = entry - cfg.sl_pips * cfg.pip_size
                tp = entry + tp_pips_used * cfg.pip_size
                entry_time = df.index[i + 1]
                adx_at_entry = adx_now
                side = "long"
                reaccel_streak = 0
            elif short_signal.iloc[i]:
                position = -1
                entry = o.iloc[i + 1] - cfg.spread / 2
                sl = entry + cfg.sl_pips * cfg.pip_size
                tp = entry - tp_pips_used * cfg.pip_size
                entry_time = df.index[i + 1]
                adx_at_entry = adx_now
                side = "short"
                reaccel_streak = 0

        if position != 0:
            accel_now = float(accel_series.iloc[i]) if accel_series is not None else np.nan
            unrealized_pnl = (c.iloc[i] - entry) * position * position_size
            unrealized_pnl_pips = unrealized_pnl / cfg.pip_size
            if reaccel_exit_cfg.enabled:
                if (
                    unrealized_pnl_pips <= -reaccel_exit_cfg.min_loss_pips
                    and not np.isnan(accel_now)
                    and accel_now > reaccel_exit_cfg.threshold
                ):
                    reaccel_streak += 1
                else:
                    reaccel_streak = 0
            if (
                reaccel_exit_cfg.enabled
                and reaccel_streak >= reaccel_exit_cfg.consecutive_bars
            ):
                if position == 1:
                    exit_price = o.iloc[i + 1] - cfg.spread / 2
                else:
                    exit_price = o.iloc[i + 1] + cfg.spread / 2
                pnl = (exit_price - entry) * position * position_size
                is_loss = pnl < 0
                trade_rows.append(
                    {
                        "entry_time": entry_time,
                        "exit_time": df.index[i + 1],
                        "side": side,
                        "size": float(position_size),
                        "adx_at_entry": float(adx_at_entry) if not np.isnan(adx_at_entry) else np.nan,
                        "entry_price": float(entry),
                        "exit_price": float(exit_price),
                        "sl_price": float(sl),
                        "tp_price": float(tp),
                        "tp_pips_used": float(tp_pips_used),
                        "exit_reason": "reaccel",
                        "accel_at_exit": float(accel_now),
                        "pnl_price": float(pnl),
                        "pnl_pips": float(pnl / cfg.pip_size),
                    }
                )
                position = 0
                entry = np.nan
                sl = np.nan
                tp = np.nan
                position_size = 1.0
                tp_pips_used = cfg.tp_pips
                adx_at_entry = np.nan
                entry_time = None
                side = ""
                reaccel_streak = 0

                if loss_brake_cfg.enabled:
                    if is_loss:
                        consecutive_losses += 1
                    else:
                        consecutive_losses = 0
                    if consecutive_losses >= loss_brake_cfg.loss_streak_trigger:
                        entry_cooldown_remaining = loss_brake_cfg.skip_entries_after_trigger
                        consecutive_losses = 0
                continue

            hi = h.iloc[i + 1]
            lo = l.iloc[i + 1]
            exit_price = None
            exit_reason = ""

            if position == 1:
                if lo <= sl:
                    exit_price = sl
                    exit_reason = "sl"
                elif hi >= tp:
                    exit_price = tp
                    exit_reason = "tp"
            else:
                if hi >= sl:
                    exit_price = sl
                    exit_reason = "sl"
                elif lo <= tp:
                    exit_price = tp
                    exit_reason = "tp"

            if exit_price is not None:
                pnl = (exit_price - entry) * position * position_size
                is_loss = pnl < 0
                trade_rows.append(
                    {
                        "entry_time": entry_time,
                        "exit_time": df.index[i + 1],
                        "side": side,
                        "size": float(position_size),
                        "adx_at_entry": float(adx_at_entry) if not np.isnan(adx_at_entry) else np.nan,
                        "entry_price": float(entry),
                        "exit_price": float(exit_price),
                        "sl_price": float(sl),
                        "tp_price": float(tp),
                        "tp_pips_used": float(tp_pips_used),
                        "exit_reason": exit_reason,
                        "accel_at_exit": float(accel_now) if not np.isnan(accel_now) else np.nan,
                        "pnl_price": float(pnl),
                        "pnl_pips": float(pnl / cfg.pip_size),
                    }
                )
                position = 0
                entry = np.nan
                sl = np.nan
                tp = np.nan
                position_size = 1.0
                tp_pips_used = cfg.tp_pips
                adx_at_entry = np.nan
                entry_time = None
                side = ""
                reaccel_streak = 0

                if loss_brake_cfg.enabled:
                    if is_loss:
                        consecutive_losses += 1
                    else:
                        consecutive_losses = 0
                    if consecutive_losses >= loss_brake_cfg.loss_streak_trigger:
                        entry_cooldown_remaining = loss_brake_cfg.skip_entries_after_trigger
                        consecutive_losses = 0

    return pd.DataFrame(trade_rows)
