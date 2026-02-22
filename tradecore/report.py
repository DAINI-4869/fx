from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    AdaptiveAdxConfig,
    BacktestConfig,
    LossBrakeConfig,
    ReaccelExitConfig,
    RegimeFilterConfig,
    StrategySpec,
    SUMMARY_DECIMALS,
    TrendDirectionConfig,
)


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
