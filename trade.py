from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SUMMARY_DECIMALS = 6
DEFAULT_CSV_PATH = "USDJPY_5m_1m.csv"


@dataclass(frozen=True)
class SignalConfig:
    span: int = 20
    qwin: int = 200
    quantile: float = 0.8
    min_periods: int = 50
    min_body_ratio: float = 0.35
    long_close_pos_max: float = 0.3
    short_close_pos_min: float = 0.7


@dataclass(frozen=True)
class RegimeFilterConfig:
    mode: str = "u-breakout"  # none | u-compress | u-breakout
    u_window: int = 200
    u_min_periods: int = 50
    u_compress_quantile: float = 0.35
    u_compress_lookback: int = 96
    u_compress_min_ratio: float = 0.2
    u_breakout_window: int = 36


@dataclass(frozen=True)
class TrendDirectionConfig:
    mode: str = "ma-slope"  # none | price-ma | ma-slope | ma-slope-band
    ma_window: int = 288
    neutral_band: float = 0.0005
    slope_eps: float = 0.0001
    slope_eps_mode: str = "fixed"  # fixed | sigma | atr
    slope_eps_k: float = 0.02
    slope_eps_window: int = 288
    atr_period: int = 14


@dataclass(frozen=True)
class BacktestConfig:
    pip_size: float = 0.01  # USDJPY
    spread_pips: float = 0.2
    sl_pips: float = 30
    tp_pips: float = 25

    @property
    def spread(self) -> float:
        return self.spread_pips * self.pip_size


@dataclass(frozen=True)
class AdaptiveAdxConfig:
    enabled: bool = True
    adx_period: int = 14
    adx_low_th: float = 18.0
    adx_high_th: float = 30.0
    low_adx_size: float = 0.6
    high_adx_tp_boost: float = 1.2


@dataclass(frozen=True)
class LossBrakeConfig:
    enabled: bool = True
    loss_streak_trigger: int = 3
    skip_entries_after_trigger: int = 12


@dataclass(frozen=True)
class ReaccelExitConfig:
    enabled: bool = True
    threshold: float = 0.0
    consecutive_bars: int = 2
    min_loss_pips: float = 15.0


@dataclass(frozen=True)
class MaCrossConfig:
    fast_window: int = 24
    slow_window: int = 96
    min_gap: float = 0.0


@dataclass(frozen=True)
class StrategySpec:
    name: str
    description: str
    supports_regime_filter: bool
    supports_trend_filter: bool
    supports_reaccel_exit: bool


DEFAULT_SIGNAL_CONFIG = SignalConfig()
DEFAULT_REGIME_CONFIG = RegimeFilterConfig()
DEFAULT_TREND_CONFIG = TrendDirectionConfig()
DEFAULT_BACKTEST_CONFIG = BacktestConfig()
DEFAULT_ADAPTIVE_ADX_CONFIG = AdaptiveAdxConfig()
DEFAULT_LOSS_BRAKE_CONFIG = LossBrakeConfig()
DEFAULT_REACCEL_EXIT_CONFIG = ReaccelExitConfig()
DEFAULT_MA_CROSS_CONFIG = MaCrossConfig()

STRATEGY_SPECS: dict[str, StrategySpec] = {
    "vol-stall": StrategySpec(
        name="vol-stall",
        description="Current overheat + stall reversal strategy",
        supports_regime_filter=True,
        supports_trend_filter=True,
        supports_reaccel_exit=True,
    ),
    "ma-cross": StrategySpec(
        name="ma-cross",
        description="Simple MA cross strategy (entry cross only)",
        supports_regime_filter=False,
        supports_trend_filter=False,
        supports_reaccel_exit=False,
    ),
}
DEFAULT_STRATEGY = "vol-stall"


def load_ohlc(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"])
    df = df.sort_values("timestamp_utc").set_index("timestamp_utc")
    return df.astype(float)


def build_signals(df: pd.DataFrame, cfg: SignalConfig) -> tuple[pd.Series, pd.Series]:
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


def print_summary(long_signal: pd.Series, short_signal: pd.Series, trades: pd.DataFrame) -> None:
    long_count = int(long_signal.sum())
    short_count = int(short_signal.sum())
    print("Long signals:", long_count)
    print("Short signals:", short_count)

    if trades.empty:
        print("No trades.")
        return

    pnls = trades["pnl_price"].to_numpy(dtype=float)
    wins = pnls[pnls > 0]
    losses = pnls[pnls < 0]
    win_rate = float(np.mean(pnls > 0))
    gross_profit = float(wins.sum())
    gross_loss = float(abs(losses.sum()))
    profit_factor = np.inf if gross_loss == 0 else gross_profit / gross_loss

    trade_count = len(pnls)
    total_pnl = float(pnls.sum())
    eq_pips = trades["pnl_pips"].cumsum()
    max_dd_pips = float((eq_pips - eq_pips.cummax()).min())
    print("Trades:", trade_count)
    print("Win rate:", round(win_rate, SUMMARY_DECIMALS))
    print("Profit factor:", round(profit_factor, SUMMARY_DECIMALS))
    print("Total PnL:", round(total_pnl, SUMMARY_DECIMALS))
    print("MaxDD (pips):", round(max_dd_pips, SUMMARY_DECIMALS))


def print_run_config(
    csv_path: Path,
    trades_out: Path,
    side: str,
    strategy_spec: StrategySpec,
    strategy_cfg_text: str,
    backtest_cfg: BacktestConfig,
    regime_cfg: RegimeFilterConfig,
    trend_cfg: TrendDirectionConfig,
    adaptive_adx_cfg: AdaptiveAdxConfig,
    loss_brake_cfg: LossBrakeConfig,
    reaccel_exit_cfg: ReaccelExitConfig,
) -> None:
    print("Run config:")
    print(f"  csv={csv_path}")
    print(f"  trades_out={trades_out}")
    print(f"  side={side}")
    print(f"  strategy={strategy_spec.name}")
    print(f"  strategy_cfg: {strategy_cfg_text}")
    print(
        "  backtest:"
        f" pip_size={backtest_cfg.pip_size},"
        f" spread_pips={backtest_cfg.spread_pips},"
        f" spread={backtest_cfg.spread},"
        f" sl_pips={backtest_cfg.sl_pips},"
        f" tp_pips={backtest_cfg.tp_pips}"
    )
    if strategy_spec.supports_regime_filter:
        print(f"  regime_filter={regime_cfg.mode}")
        if regime_cfg.mode == "u-compress":
            print(
                "  regime:"
                f" u_window={regime_cfg.u_window},"
                f" u_min_periods={regime_cfg.u_min_periods},"
                f" u_compress_quantile={regime_cfg.u_compress_quantile},"
                f" u_compress_lookback={regime_cfg.u_compress_lookback},"
                f" u_compress_min_ratio={regime_cfg.u_compress_min_ratio}"
            )
        elif regime_cfg.mode == "u-breakout":
            print(
                "  regime:"
                f" u_window={regime_cfg.u_window},"
                f" u_min_periods={regime_cfg.u_min_periods},"
                f" u_compress_quantile={regime_cfg.u_compress_quantile},"
                f" u_breakout_window={regime_cfg.u_breakout_window}"
            )
    else:
        print("  regime_filter=(not supported by this strategy)")

    if strategy_spec.supports_trend_filter:
        print(f"  trend_filter={trend_cfg.mode}")
        if trend_cfg.mode == "price-ma":
            print(
                "  trend:"
                f" ma_window={trend_cfg.ma_window},"
                f" neutral_band={trend_cfg.neutral_band}"
            )
        elif trend_cfg.mode == "ma-slope":
            print(
                "  trend:"
                f" ma_window={trend_cfg.ma_window},"
                f" slope_eps={trend_cfg.slope_eps},"
                f" slope_eps_mode={trend_cfg.slope_eps_mode},"
                f" slope_eps_k={trend_cfg.slope_eps_k},"
                f" slope_eps_window={trend_cfg.slope_eps_window},"
                f" atr_period={trend_cfg.atr_period}"
            )
        elif trend_cfg.mode == "ma-slope-band":
            print(
                "  trend:"
                f" ma_window={trend_cfg.ma_window},"
                f" slope_eps={trend_cfg.slope_eps},"
                f" neutral_band={trend_cfg.neutral_band},"
                f" slope_eps_mode={trend_cfg.slope_eps_mode},"
                f" slope_eps_k={trend_cfg.slope_eps_k},"
                f" slope_eps_window={trend_cfg.slope_eps_window},"
                f" atr_period={trend_cfg.atr_period}"
            )
    else:
        print("  trend_filter=(not supported by this strategy)")

    print(f"  adaptive_adx={adaptive_adx_cfg.enabled}")
    if adaptive_adx_cfg.enabled:
        print(
            "  adaptive:"
            f" adx_period={adaptive_adx_cfg.adx_period},"
            f" adx_low_th={adaptive_adx_cfg.adx_low_th},"
            f" adx_high_th={adaptive_adx_cfg.adx_high_th},"
            f" low_adx_size={adaptive_adx_cfg.low_adx_size},"
            f" high_adx_tp_boost={adaptive_adx_cfg.high_adx_tp_boost}"
        )
    print(f"  loss_brake={loss_brake_cfg.enabled}")
    if loss_brake_cfg.enabled:
        print(
            "  loss_brake_cfg:"
            f" loss_streak_trigger={loss_brake_cfg.loss_streak_trigger},"
            f" skip_entries_after_trigger={loss_brake_cfg.skip_entries_after_trigger}"
        )
    if strategy_spec.supports_reaccel_exit:
        print(f"  reaccel_exit={reaccel_exit_cfg.enabled}")
        if reaccel_exit_cfg.enabled:
            print(
                "  reaccel_exit_cfg:"
                f" threshold={reaccel_exit_cfg.threshold},"
                f" consecutive_bars={reaccel_exit_cfg.consecutive_bars},"
                f" min_loss_pips={reaccel_exit_cfg.min_loss_pips}"
            )
    else:
        print("  reaccel_exit=(not supported by this strategy)")


def strategy_choices_help() -> str:
    choices = ", ".join(f"{name}" for name in sorted(STRATEGY_SPECS))
    return f"Strategy name ({choices}, default: {DEFAULT_STRATEGY})"


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--csv", default=DEFAULT_CSV_PATH, help=f"Path to OHLCV CSV (default: {DEFAULT_CSV_PATH})")
    parser.add_argument("--trades-out", default=None, help="Path to output trade history CSV (default: <input_stem>_trades.csv)")
    parser.add_argument("--strategy", choices=sorted(STRATEGY_SPECS), default=DEFAULT_STRATEGY, help=strategy_choices_help())
    parser.add_argument("--side", choices=["both", "long", "short"], default="both", help="Trade side selection (default: both)")
    parser.add_argument("--pip-size", type=float, default=DEFAULT_BACKTEST_CONFIG.pip_size, help=f"Pip size of the instrument (default: {DEFAULT_BACKTEST_CONFIG.pip_size})")
    parser.add_argument("--spread-pips", type=float, default=DEFAULT_BACKTEST_CONFIG.spread_pips, help=f"Spread in pips (default: {DEFAULT_BACKTEST_CONFIG.spread_pips})")
    parser.add_argument("--sl-pips", type=float, default=DEFAULT_BACKTEST_CONFIG.sl_pips, help=f"Stop-loss in pips (default: {DEFAULT_BACKTEST_CONFIG.sl_pips})")
    parser.add_argument("--tp-pips", type=float, default=DEFAULT_BACKTEST_CONFIG.tp_pips, help=f"Take-profit in pips (default: {DEFAULT_BACKTEST_CONFIG.tp_pips})")


def add_vol_stall_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--span", type=int, default=DEFAULT_SIGNAL_CONFIG.span, help=f"EWMA span for variance estimation (default: {DEFAULT_SIGNAL_CONFIG.span})")
    parser.add_argument("--qwin", type=int, default=DEFAULT_SIGNAL_CONFIG.qwin, help=f"Rolling window for overheat quantile (default: {DEFAULT_SIGNAL_CONFIG.qwin})")
    parser.add_argument("--quantile", type=float, default=DEFAULT_SIGNAL_CONFIG.quantile, help=f"Overheat quantile threshold (default: {DEFAULT_SIGNAL_CONFIG.quantile})")
    parser.add_argument("--min-periods", type=int, default=DEFAULT_SIGNAL_CONFIG.min_periods, help=f"Min periods for overheat rolling quantile (default: {DEFAULT_SIGNAL_CONFIG.min_periods})")
    parser.add_argument("--min-body-ratio", type=float, default=DEFAULT_SIGNAL_CONFIG.min_body_ratio, help=f"Minimum body/range ratio filter (default: {DEFAULT_SIGNAL_CONFIG.min_body_ratio})")
    parser.add_argument("--long-close-pos-max", type=float, default=DEFAULT_SIGNAL_CONFIG.long_close_pos_max, help=f"Long signal close-position upper bound (default: {DEFAULT_SIGNAL_CONFIG.long_close_pos_max})")
    parser.add_argument("--short-close-pos-min", type=float, default=DEFAULT_SIGNAL_CONFIG.short_close_pos_min, help=f"Short signal close-position lower bound (default: {DEFAULT_SIGNAL_CONFIG.short_close_pos_min})")


def add_ma_cross_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ma-cross-fast-window", type=int, default=DEFAULT_MA_CROSS_CONFIG.fast_window, help=f"Fast MA window for ma-cross strategy (default: {DEFAULT_MA_CROSS_CONFIG.fast_window})")
    parser.add_argument("--ma-cross-slow-window", type=int, default=DEFAULT_MA_CROSS_CONFIG.slow_window, help=f"Slow MA window for ma-cross strategy (default: {DEFAULT_MA_CROSS_CONFIG.slow_window})")
    parser.add_argument("--ma-cross-min-gap", type=float, default=DEFAULT_MA_CROSS_CONFIG.min_gap, help=f"Minimum MA gap to trigger entry in ma-cross strategy (default: {DEFAULT_MA_CROSS_CONFIG.min_gap})")


def add_regime_filter_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--regime-filter", choices=["none", "u-compress", "u-breakout"], default=DEFAULT_REGIME_CONFIG.mode, help=f"Regime filter mode (default: {DEFAULT_REGIME_CONFIG.mode})")
    parser.add_argument("--u-window", type=int, default=DEFAULT_REGIME_CONFIG.u_window, help=f"Rolling window for u-compression filter (default: {DEFAULT_REGIME_CONFIG.u_window})")
    parser.add_argument("--u-min-periods", type=int, default=DEFAULT_REGIME_CONFIG.u_min_periods, help=f"Min periods for rolling quantile in u filter (default: {DEFAULT_REGIME_CONFIG.u_min_periods})")
    parser.add_argument("--u-compress-quantile", type=float, default=DEFAULT_REGIME_CONFIG.u_compress_quantile, help=f"Compression quantile in u filter (default: {DEFAULT_REGIME_CONFIG.u_compress_quantile})")
    parser.add_argument("--u-compress-lookback", type=int, default=DEFAULT_REGIME_CONFIG.u_compress_lookback, help=f"Compression lookback in bars for u-compress mode (default: {DEFAULT_REGIME_CONFIG.u_compress_lookback})")
    parser.add_argument("--u-compress-min-ratio", type=float, default=DEFAULT_REGIME_CONFIG.u_compress_min_ratio, help=f"Compression min ratio in lookback for u-compress mode (default: {DEFAULT_REGIME_CONFIG.u_compress_min_ratio})")
    parser.add_argument("--u-breakout-window", type=int, default=DEFAULT_REGIME_CONFIG.u_breakout_window, help=f"Bars allowed after leaving compression for u-breakout mode (default: {DEFAULT_REGIME_CONFIG.u_breakout_window})")


def add_trend_filter_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--trend-filter", choices=["none", "price-ma", "ma-slope", "ma-slope-band"], default=DEFAULT_TREND_CONFIG.mode, help=f"Trend direction filter mode (default: {DEFAULT_TREND_CONFIG.mode})")
    parser.add_argument("--trend-ma-window", type=int, default=DEFAULT_TREND_CONFIG.ma_window, help=f"MA window used by trend filter (default: {DEFAULT_TREND_CONFIG.ma_window})")
    parser.add_argument("--trend-neutral-band", type=float, default=DEFAULT_TREND_CONFIG.neutral_band, help=f"Neutral band ratio around MA for price-ma/mixed mode (default: {DEFAULT_TREND_CONFIG.neutral_band})")
    parser.add_argument("--trend-slope-eps", type=float, default=DEFAULT_TREND_CONFIG.slope_eps, help=f"Slope epsilon for fixed mode (default: {DEFAULT_TREND_CONFIG.slope_eps})")
    parser.add_argument("--trend-slope-eps-mode", choices=["fixed", "sigma", "atr"], default=DEFAULT_TREND_CONFIG.slope_eps_mode, help=f"Slope epsilon mode for ma-slope modes (default: {DEFAULT_TREND_CONFIG.slope_eps_mode})")
    parser.add_argument("--trend-slope-eps-k", type=float, default=DEFAULT_TREND_CONFIG.slope_eps_k, help=f"Multiplier k for sigma/atr epsilon mode (default: {DEFAULT_TREND_CONFIG.slope_eps_k})")
    parser.add_argument("--trend-slope-eps-window", type=int, default=DEFAULT_TREND_CONFIG.slope_eps_window, help=f"Rolling window for sigma epsilon mode (default: {DEFAULT_TREND_CONFIG.slope_eps_window})")
    parser.add_argument("--trend-atr-period", type=int, default=DEFAULT_TREND_CONFIG.atr_period, help=f"ATR period for atr epsilon mode (default: {DEFAULT_TREND_CONFIG.atr_period})")


def add_adaptive_adx_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--adaptive-adx",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ADAPTIVE_ADX_CONFIG.enabled,
        help="Enable/disable ADX-based adaptive sizing/TP "
        f"(default: {DEFAULT_ADAPTIVE_ADX_CONFIG.enabled})",
    )
    parser.add_argument("--adx-period", type=int, default=DEFAULT_ADAPTIVE_ADX_CONFIG.adx_period, help=f"ADX period for adaptive mode (default: {DEFAULT_ADAPTIVE_ADX_CONFIG.adx_period})")
    parser.add_argument("--adx-low-th", type=float, default=DEFAULT_ADAPTIVE_ADX_CONFIG.adx_low_th, help=f"Low ADX threshold for size reduction (default: {DEFAULT_ADAPTIVE_ADX_CONFIG.adx_low_th})")
    parser.add_argument("--adx-high-th", type=float, default=DEFAULT_ADAPTIVE_ADX_CONFIG.adx_high_th, help=f"High ADX threshold for TP boost (default: {DEFAULT_ADAPTIVE_ADX_CONFIG.adx_high_th})")
    parser.add_argument("--low-adx-size", type=float, default=DEFAULT_ADAPTIVE_ADX_CONFIG.low_adx_size, help=f"Position size multiplier when ADX < low threshold (default: {DEFAULT_ADAPTIVE_ADX_CONFIG.low_adx_size})")
    parser.add_argument("--high-adx-tp-boost", type=float, default=DEFAULT_ADAPTIVE_ADX_CONFIG.high_adx_tp_boost, help=f"TP multiplier when ADX > high threshold (default: {DEFAULT_ADAPTIVE_ADX_CONFIG.high_adx_tp_boost})")


def add_loss_brake_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--loss-brake",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_LOSS_BRAKE_CONFIG.enabled,
        help="Enable/disable loss streak brake "
        f"(default: {DEFAULT_LOSS_BRAKE_CONFIG.enabled})",
    )
    parser.add_argument(
        "--loss-streak-trigger",
        type=int,
        default=DEFAULT_LOSS_BRAKE_CONFIG.loss_streak_trigger,
        help="Trigger brake after this many consecutive losses "
        f"(default: {DEFAULT_LOSS_BRAKE_CONFIG.loss_streak_trigger})",
    )
    parser.add_argument(
        "--skip-entries-after-trigger",
        type=int,
        default=DEFAULT_LOSS_BRAKE_CONFIG.skip_entries_after_trigger,
        help="Skip this many next entry opportunities after brake trigger "
        f"(default: {DEFAULT_LOSS_BRAKE_CONFIG.skip_entries_after_trigger})",
    )


def add_reaccel_exit_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--reaccel-exit",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_REACCEL_EXIT_CONFIG.enabled,
        help="Enable/disable re-acceleration exit (a > threshold) "
        f"(default: {DEFAULT_REACCEL_EXIT_CONFIG.enabled})",
    )
    parser.add_argument(
        "--reaccel-threshold",
        type=float,
        default=DEFAULT_REACCEL_EXIT_CONFIG.threshold,
        help="Acceleration threshold for re-acceleration exit "
        f"(default: {DEFAULT_REACCEL_EXIT_CONFIG.threshold})",
    )
    parser.add_argument(
        "--reaccel-consecutive-bars",
        type=int,
        default=DEFAULT_REACCEL_EXIT_CONFIG.consecutive_bars,
        help="Require this many consecutive bars with a > threshold before exit "
        f"(default: {DEFAULT_REACCEL_EXIT_CONFIG.consecutive_bars})",
    )
    parser.add_argument(
        "--reaccel-min-loss-pips",
        type=float,
        default=DEFAULT_REACCEL_EXIT_CONFIG.min_loss_pips,
        help="Enable re-accel exit only when unrealized loss is at least this many pips "
        f"(default: {DEFAULT_REACCEL_EXIT_CONFIG.min_loss_pips})",
    )


def build_parser_for_strategy(strategy_name: str) -> argparse.ArgumentParser:
    strategy_spec = STRATEGY_SPECS[strategy_name]
    parser = argparse.ArgumentParser(description="Run strategy backtest with shared execution/risk engine.")
    add_common_args(parser)
    if strategy_name == "vol-stall":
        add_vol_stall_args(parser)
    elif strategy_name == "ma-cross":
        add_ma_cross_args(parser)
    else:
        raise ValueError(f"Unsupported strategy: {strategy_name}")

    if strategy_spec.supports_regime_filter:
        add_regime_filter_args(parser)
    if strategy_spec.supports_trend_filter:
        add_trend_filter_args(parser)

    add_adaptive_adx_args(parser)
    add_loss_brake_args(parser)
    if strategy_spec.supports_reaccel_exit:
        add_reaccel_exit_args(parser)

    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    if argv is None:
        argv = sys.argv[1:]

    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--strategy", choices=sorted(STRATEGY_SPECS), default=DEFAULT_STRATEGY)
    known, _ = bootstrap.parse_known_args(argv)
    parser = build_parser_for_strategy(known.strategy)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    strategy_spec = STRATEGY_SPECS[args.strategy]
    csv_path = Path(args.csv)
    trades_out = Path(args.trades_out) if args.trades_out else csv_path.with_name(f"{csv_path.stem}_trades.csv")

    signal_cfg: SignalConfig | None = None
    ma_cross_cfg: MaCrossConfig | None = None
    strategy_cfg_text = ""
    accel_span: int | None = None

    if args.strategy == "vol-stall":
        signal_cfg = SignalConfig(
            span=args.span,
            qwin=args.qwin,
            quantile=args.quantile,
            min_periods=args.min_periods,
            min_body_ratio=args.min_body_ratio,
            long_close_pos_max=args.long_close_pos_max,
            short_close_pos_min=args.short_close_pos_min,
        )
        strategy_cfg_text = (
            f"span={signal_cfg.span}, qwin={signal_cfg.qwin}, quantile={signal_cfg.quantile}, "
            f"min_periods={signal_cfg.min_periods}, min_body_ratio={signal_cfg.min_body_ratio}, "
            f"long_close_pos_max={signal_cfg.long_close_pos_max}, short_close_pos_min={signal_cfg.short_close_pos_min}"
        )
        accel_span = signal_cfg.span
    elif args.strategy == "ma-cross":
        ma_cross_cfg = MaCrossConfig(
            fast_window=args.ma_cross_fast_window,
            slow_window=args.ma_cross_slow_window,
            min_gap=args.ma_cross_min_gap,
        )
        strategy_cfg_text = (
            f"fast_window={ma_cross_cfg.fast_window}, "
            f"slow_window={ma_cross_cfg.slow_window}, min_gap={ma_cross_cfg.min_gap}"
        )
    else:
        raise ValueError(f"Unsupported strategy: {args.strategy}")

    backtest_cfg = BacktestConfig(
        pip_size=args.pip_size,
        spread_pips=args.spread_pips,
        sl_pips=args.sl_pips,
        tp_pips=args.tp_pips,
    )

    regime_cfg = RegimeFilterConfig(mode="none")
    if strategy_spec.supports_regime_filter:
        regime_cfg = RegimeFilterConfig(
            mode=args.regime_filter,
            u_window=args.u_window,
            u_min_periods=args.u_min_periods,
            u_compress_quantile=args.u_compress_quantile,
            u_compress_lookback=args.u_compress_lookback,
            u_compress_min_ratio=args.u_compress_min_ratio,
            u_breakout_window=args.u_breakout_window,
        )

    trend_cfg = TrendDirectionConfig(mode="none")
    if strategy_spec.supports_trend_filter:
        trend_cfg = TrendDirectionConfig(
            mode=args.trend_filter,
            ma_window=args.trend_ma_window,
            neutral_band=args.trend_neutral_band,
            slope_eps=args.trend_slope_eps,
            slope_eps_mode=args.trend_slope_eps_mode,
            slope_eps_k=args.trend_slope_eps_k,
            slope_eps_window=args.trend_slope_eps_window,
            atr_period=args.trend_atr_period,
        )

    adaptive_adx_cfg = AdaptiveAdxConfig(
        enabled=args.adaptive_adx,
        adx_period=args.adx_period,
        adx_low_th=args.adx_low_th,
        adx_high_th=args.adx_high_th,
        low_adx_size=args.low_adx_size,
        high_adx_tp_boost=args.high_adx_tp_boost,
    )
    loss_brake_cfg = LossBrakeConfig(
        enabled=args.loss_brake,
        loss_streak_trigger=args.loss_streak_trigger,
        skip_entries_after_trigger=args.skip_entries_after_trigger,
    )
    reaccel_exit_cfg = ReaccelExitConfig(enabled=False)
    if strategy_spec.supports_reaccel_exit:
        reaccel_exit_cfg = ReaccelExitConfig(
            enabled=args.reaccel_exit,
            threshold=args.reaccel_threshold,
            consecutive_bars=args.reaccel_consecutive_bars,
            min_loss_pips=args.reaccel_min_loss_pips,
        )

    if adaptive_adx_cfg.adx_low_th >= adaptive_adx_cfg.adx_high_th:
        raise ValueError("--adx-low-th must be smaller than --adx-high-th")
    if loss_brake_cfg.loss_streak_trigger <= 0:
        raise ValueError("--loss-streak-trigger must be > 0")
    if loss_brake_cfg.skip_entries_after_trigger < 0:
        raise ValueError("--skip-entries-after-trigger must be >= 0")
    if ma_cross_cfg is not None and ma_cross_cfg.fast_window >= ma_cross_cfg.slow_window:
        raise ValueError("--ma-cross-fast-window must be smaller than --ma-cross-slow-window")
    if strategy_spec.supports_reaccel_exit:
        if reaccel_exit_cfg.consecutive_bars <= 0:
            raise ValueError("--reaccel-consecutive-bars must be > 0")
        if reaccel_exit_cfg.min_loss_pips < 0:
            raise ValueError("--reaccel-min-loss-pips must be >= 0")
    if reaccel_exit_cfg.enabled and accel_span is None:
        raise ValueError(f"--reaccel-exit is not available for strategy={args.strategy}")

    df = load_ohlc(args.csv)

    print_run_config(
        csv_path=csv_path,
        trades_out=trades_out,
        side=args.side,
        strategy_spec=strategy_spec,
        strategy_cfg_text=strategy_cfg_text,
        backtest_cfg=backtest_cfg,
        regime_cfg=regime_cfg,
        trend_cfg=trend_cfg,
        adaptive_adx_cfg=adaptive_adx_cfg,
        loss_brake_cfg=loss_brake_cfg,
        reaccel_exit_cfg=reaccel_exit_cfg,
    )

    if args.strategy == "vol-stall":
        if signal_cfg is None:
            raise RuntimeError("signal config must exist for vol-stall")
        raw_long_signal, raw_short_signal = build_signals(df, signal_cfg)
    elif args.strategy == "ma-cross":
        if ma_cross_cfg is None:
            raise RuntimeError("ma-cross config must exist for ma-cross strategy")
        raw_long_signal, raw_short_signal = build_ma_cross_signals(df, ma_cross_cfg)
    else:
        raise ValueError(f"Unsupported strategy: {args.strategy}")

    regime_ok = pd.Series(True, index=df.index)
    long_signal = raw_long_signal
    short_signal = raw_short_signal
    if strategy_spec.supports_regime_filter:
        if signal_cfg is None:
            raise RuntimeError("regime filter needs signal config with span")
        long_signal, short_signal, regime_ok = apply_regime_filter(
            df=df,
            long_signal=raw_long_signal,
            short_signal=raw_short_signal,
            signal_cfg=signal_cfg,
            regime_cfg=regime_cfg,
        )

    trend_ok = pd.Series(True, index=df.index)
    if strategy_spec.supports_trend_filter:
        long_signal, short_signal, trend_ok = apply_trend_direction_filter(
            df=df,
            long_signal=long_signal,
            short_signal=short_signal,
            trend_cfg=trend_cfg,
        )

    if args.side == "long":
        short_signal = pd.Series(False, index=short_signal.index)
    elif args.side == "short":
        long_signal = pd.Series(False, index=long_signal.index)

    adx_series = compute_adx(df, adaptive_adx_cfg.adx_period) if adaptive_adx_cfg.enabled else None
    accel_series = compute_acceleration_series(df, span=accel_span) if reaccel_exit_cfg.enabled else None

    trades = run_backtest(
        df=df,
        long_signal=long_signal,
        short_signal=short_signal,
        cfg=backtest_cfg,
        adaptive_adx_cfg=adaptive_adx_cfg,
        loss_brake_cfg=loss_brake_cfg,
        reaccel_exit_cfg=reaccel_exit_cfg,
        adx_series=adx_series,
        accel_series=accel_series,
    )
    trades.to_csv(trades_out, index=False)

    print(f"Trade history written to: {trades_out}")
    if args.side != "both":
        print(f"Side mode: {args.side}")

    if strategy_spec.supports_regime_filter and regime_cfg.mode != "none":
        blocked = int((~regime_ok).sum())
        if regime_cfg.mode == "u-compress":
            print(
                f"Regime filter: {regime_cfg.mode} "
                f"(u_window={regime_cfg.u_window}, compress_q={regime_cfg.u_compress_quantile}, "
                f"lookback={regime_cfg.u_compress_lookback}, min_ratio={regime_cfg.u_compress_min_ratio}) "
                f"blocked bars: {blocked}"
            )
        else:
            print(
                f"Regime filter: {regime_cfg.mode} "
                f"(u_window={regime_cfg.u_window}, compress_q={regime_cfg.u_compress_quantile}, "
                f"breakout_window={regime_cfg.u_breakout_window}) "
                f"blocked bars: {blocked}"
            )

    if strategy_spec.supports_trend_filter and trend_cfg.mode != "none":
        trend_blocked = int((~trend_ok).sum())
        if trend_cfg.mode == "price-ma":
            print(
                f"Trend filter: {trend_cfg.mode} "
                f"(ma_window={trend_cfg.ma_window}, neutral_band={trend_cfg.neutral_band}) "
                f"blocked bars: {trend_blocked}"
            )
        elif trend_cfg.mode == "ma-slope":
            print(
                f"Trend filter: {trend_cfg.mode} "
                f"(ma_window={trend_cfg.ma_window}, slope_eps={trend_cfg.slope_eps}, "
                f"slope_eps_mode={trend_cfg.slope_eps_mode}, slope_eps_k={trend_cfg.slope_eps_k}, "
                f"slope_eps_window={trend_cfg.slope_eps_window}, atr_period={trend_cfg.atr_period}) "
                f"blocked bars: {trend_blocked}"
            )
        else:
            print(
                f"Trend filter: {trend_cfg.mode} "
                f"(ma_window={trend_cfg.ma_window}, slope_eps={trend_cfg.slope_eps}, "
                f"neutral_band={trend_cfg.neutral_band}, slope_eps_mode={trend_cfg.slope_eps_mode}, "
                f"slope_eps_k={trend_cfg.slope_eps_k}, slope_eps_window={trend_cfg.slope_eps_window}, "
                f"atr_period={trend_cfg.atr_period}) "
                f"blocked bars: {trend_blocked}"
            )

    if adaptive_adx_cfg.enabled:
        print(
            "Adaptive ADX: "
            f"period={adaptive_adx_cfg.adx_period}, "
            f"low_th={adaptive_adx_cfg.adx_low_th}, "
            f"high_th={adaptive_adx_cfg.adx_high_th}, "
            f"low_size={adaptive_adx_cfg.low_adx_size}, "
            f"high_tp_boost={adaptive_adx_cfg.high_adx_tp_boost}"
        )
    if loss_brake_cfg.enabled:
        print(
            "Loss Brake: "
            f"trigger={loss_brake_cfg.loss_streak_trigger}, "
            f"skip_entries={loss_brake_cfg.skip_entries_after_trigger}"
        )
    if strategy_spec.supports_reaccel_exit and reaccel_exit_cfg.enabled:
        print(
            "Reaccel Exit: "
            f"threshold={reaccel_exit_cfg.threshold}, "
            f"consecutive_bars={reaccel_exit_cfg.consecutive_bars}, "
            f"min_loss_pips={reaccel_exit_cfg.min_loss_pips}"
        )

    print_summary(long_signal, short_signal, trades)


if __name__ == "__main__":
    main()
