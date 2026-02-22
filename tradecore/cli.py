from __future__ import annotations

import argparse
import sys

from .config import (
    DEFAULT_ADAPTIVE_ADX_CONFIG,
    DEFAULT_BACKTEST_CONFIG,
    DEFAULT_CSV_PATH,
    DEFAULT_LOSS_BRAKE_CONFIG,
    DEFAULT_MA_CROSS_CONFIG,
    DEFAULT_REACCEL_EXIT_CONFIG,
    DEFAULT_REGIME_CONFIG,
    DEFAULT_SIGNAL_CONFIG,
    DEFAULT_STRATEGY,
    DEFAULT_TREND_CONFIG,
    STRATEGY_SPECS,
)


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
