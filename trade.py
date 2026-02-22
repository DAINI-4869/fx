from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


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
    mode: str = "none"  # none | u-compress | u-breakout
    u_window: int = 200
    u_min_periods: int = 50
    u_compress_quantile: float = 0.35
    u_compress_lookback: int = 96
    u_compress_min_ratio: float = 0.2
    u_breakout_window: int = 24


@dataclass(frozen=True)
class BacktestConfig:
    pip_size: float = 0.01  # USDJPY
    spread_pips: float = 0.2
    sl_pips: float = 100
    tp_pips: float = 10

    @property
    def spread(self) -> float:
        return self.spread_pips * self.pip_size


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

    # pisp（レンジ率）
    x = np.log(h / l)
    xsq = x.pow(2)

    # EWMA分散と標準偏差
    v = xsq.ewm(span=cfg.span, adjust=False).mean()
    sigma = np.sqrt(v)

    # log(sigma) とその2階差分（加速度）
    u_series = pd.Series(np.log(np.maximum(sigma.to_numpy(), 1e-12)), index=df.index)
    a = u_series.diff().diff()

    # 過熱（上位80%）
    u_q = u_series.rolling(cfg.qwin, min_periods=cfg.min_periods).quantile(cfg.quantile)
    overheat = u_series >= u_q

    # ヒゲ排除
    rng = (h - l).replace(0, np.nan)
    body_ratio = (c - o).abs() / rng
    close_pos = (c - l) / rng

    stall = a < 0
    not_wick = body_ratio >= cfg.min_body_ratio

    long_signal = overheat & stall & not_wick & (close_pos <= cfg.long_close_pos_max)
    short_signal = overheat & stall & not_wick & (close_pos >= cfg.short_close_pos_min)
    return long_signal.fillna(False), short_signal.fillna(False)


def compute_u_series(df: pd.DataFrame, span: int) -> pd.Series:
    h = df["high"]
    l = df["low"]
    x = np.log(h / l)
    xsq = x.pow(2)
    v = xsq.ewm(span=span, adjust=False).mean()
    sigma = np.sqrt(v)
    u = np.log(np.maximum(sigma.to_numpy(), 1e-12))
    return pd.Series(u, index=df.index)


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

    if regime_cfg.mode == "u-compress":
        u_series = compute_u_series(df, span=signal_cfg.span)
        u_low_q = u_series.rolling(
            regime_cfg.u_window,
            min_periods=regime_cfg.u_min_periods,
        ).quantile(regime_cfg.u_compress_quantile)
        compress_now = (u_series <= u_low_q).fillna(False)
        compress_ratio_recent = (
            compress_now.shift(1)
            .rolling(regime_cfg.u_compress_lookback, min_periods=1)
            .mean()
        )
        regime_ok = (compress_ratio_recent >= regime_cfg.u_compress_min_ratio).fillna(False)
        return (long_signal & regime_ok), (short_signal & regime_ok), regime_ok

    if regime_cfg.mode == "u-breakout":
        u_series = compute_u_series(df, span=signal_cfg.span)
        u_low_q = u_series.rolling(
            regime_cfg.u_window,
            min_periods=regime_cfg.u_min_periods,
        ).quantile(regime_cfg.u_compress_quantile)
        compress_now = (u_series <= u_low_q).fillna(False)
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


def run_backtest(
    df: pd.DataFrame,
    long_signal: pd.Series,
    short_signal: pd.Series,
    cfg: BacktestConfig,
) -> pd.DataFrame:
    o = df["open"]
    h = df["high"]
    l = df["low"]

    position = 0
    entry = np.nan
    sl = np.nan
    tp = np.nan
    entry_time = None
    side = ""
    trade_rows: list[dict[str, float | str | pd.Timestamp]] = []

    for i in range(len(df) - 1):
        if position == 0:
            if long_signal.iloc[i]:
                position = 1
                entry = o.iloc[i + 1] + cfg.spread / 2
                sl = entry - cfg.sl_pips * cfg.pip_size
                tp = entry + cfg.tp_pips * cfg.pip_size
                entry_time = df.index[i + 1]
                side = "long"
            elif short_signal.iloc[i]:
                position = -1
                entry = o.iloc[i + 1] - cfg.spread / 2
                sl = entry + cfg.sl_pips * cfg.pip_size
                tp = entry - cfg.tp_pips * cfg.pip_size
                entry_time = df.index[i + 1]
                side = "short"

        if position != 0:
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
                pnl = (exit_price - entry) * position
                trade_rows.append(
                    {
                        "entry_time": entry_time,
                        "exit_time": df.index[i + 1],
                        "side": side,
                        "entry_price": float(entry),
                        "exit_price": float(exit_price),
                        "sl_price": float(sl),
                        "tp_price": float(tp),
                        "exit_reason": exit_reason,
                        "pnl_price": float(pnl),
                        "pnl_pips": float(pnl / cfg.pip_size),
                    }
                )
                position = 0
                entry = np.nan
                entry_time = None
                side = ""

    return pd.DataFrame(trade_rows)


def print_summary(long_signal: pd.Series, short_signal: pd.Series, trades: pd.DataFrame) -> None:
    print("Long signals:", int(long_signal.sum()))
    print("Short signals:", int(short_signal.sum()))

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

    print("Trades:", len(pnls))
    print("Win rate:", win_rate)
    print("Profit factor:", profit_factor)
    print("Total PnL:", float(pnls.sum()))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run signal generation and simple backtest.")
    parser.add_argument(
        "--csv",
        default="USDJPY_5m_1m.csv",
        help="Path to OHLCV CSV (default: USDJPY_5m_1m.csv)",
    )
    parser.add_argument(
        "--trades-out",
        default=None,
        help="Path to output trade history CSV (default: <input_stem>_trades.csv)",
    )
    parser.add_argument(
        "--sl-pips",
        type=float,
        default=100.0,
        help="Stop-loss in pips (default: 100.0)",
    )
    parser.add_argument(
        "--tp-pips",
        type=float,
        default=10.0,
        help="Take-profit in pips (default: 10.0)",
    )
    parser.add_argument(
        "--side",
        choices=["both", "long", "short"],
        default="both",
        help="Trade side selection (default: both)",
    )
    parser.add_argument(
        "--regime-filter",
        choices=["none", "u-compress", "u-breakout"],
        default="none",
        help="Regime filter mode (default: none)",
    )
    parser.add_argument(
        "--u-window",
        type=int,
        default=200,
        help="Rolling window for u-compression filter (default: 200)",
    )
    parser.add_argument(
        "--u-min-periods",
        type=int,
        default=50,
        help="Min periods for rolling quantile in u filter (default: 50)",
    )
    parser.add_argument(
        "--u-compress-quantile",
        type=float,
        default=0.35,
        help="Allow entries only when u <= rolling quantile(u) (default: 0.35)",
    )
    parser.add_argument(
        "--u-compress-lookback",
        type=int,
        default=96,
        help="Require compression observed within this many bars (default: 96)",
    )
    parser.add_argument(
        "--u-compress-min-ratio",
        type=float,
        default=0.2,
        help="Min compression ratio in lookback window (default: 0.2)",
    )
    parser.add_argument(
        "--u-breakout-window",
        type=int,
        default=24,
        help="Allow entries only within this many bars after leaving compression (default: 24)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    csv_path = Path(args.csv)
    trades_out = Path(args.trades_out) if args.trades_out else csv_path.with_name(
        f"{csv_path.stem}_trades.csv"
    )

    df = load_ohlc(args.csv)
    signal_cfg = SignalConfig()
    backtest_cfg = BacktestConfig(sl_pips=args.sl_pips, tp_pips=args.tp_pips)
    regime_cfg = RegimeFilterConfig(
        mode=args.regime_filter,
        u_window=args.u_window,
        u_min_periods=args.u_min_periods,
        u_compress_quantile=args.u_compress_quantile,
        u_compress_lookback=args.u_compress_lookback,
        u_compress_min_ratio=args.u_compress_min_ratio,
        u_breakout_window=args.u_breakout_window,
    )

    raw_long_signal, raw_short_signal = build_signals(df, signal_cfg)
    long_signal, short_signal, regime_ok = apply_regime_filter(
        df=df,
        long_signal=raw_long_signal,
        short_signal=raw_short_signal,
        signal_cfg=signal_cfg,
        regime_cfg=regime_cfg,
    )
    if args.side == "long":
        short_signal = pd.Series(False, index=short_signal.index)
    elif args.side == "short":
        long_signal = pd.Series(False, index=long_signal.index)

    trades = run_backtest(df, long_signal, short_signal, backtest_cfg)
    trades.to_csv(trades_out, index=False)
    print(f"Trade history written to: {trades_out}")
    if args.side != "both":
        print(f"Side mode: {args.side}")
    if regime_cfg.mode != "none":
        blocked = int((~regime_ok).sum())
        if regime_cfg.mode == "u-compress":
            print(
                f"Regime filter: {regime_cfg.mode} "
                f"(u_window={regime_cfg.u_window}, compress_q={regime_cfg.u_compress_quantile}, "
                f"lookback={regime_cfg.u_compress_lookback}, min_ratio={regime_cfg.u_compress_min_ratio}) "
                f"blocked bars: {blocked}",
            )
        else:
            print(
                f"Regime filter: {regime_cfg.mode} "
                f"(u_window={regime_cfg.u_window}, compress_q={regime_cfg.u_compress_quantile}, "
                f"breakout_window={regime_cfg.u_breakout_window}) "
                f"blocked bars: {blocked}",
            )
    print_summary(long_signal, short_signal, trades)


if __name__ == "__main__":
    main()
