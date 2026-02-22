from __future__ import annotations

from pathlib import Path

import pandas as pd

from .cli import parse_args
from .config import (
    AdaptiveAdxConfig,
    BacktestConfig,
    LossBrakeConfig,
    MaCrossConfig,
    ReaccelExitConfig,
    RegimeFilterConfig,
    STRATEGY_SPECS,
    SignalConfig,
    TrendDirectionConfig,
)
from .data import load_ohlc
from .engine import run_backtest
from .filters import apply_regime_filter, apply_trend_direction_filter
from .indicators import compute_acceleration_series, compute_adx
from .report import print_run_config, print_summary
from .strategies import build_ma_cross_signals, build_vol_stall_signals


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
        raw_long_signal, raw_short_signal = build_vol_stall_signals(df, signal_cfg)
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
