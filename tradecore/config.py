from __future__ import annotations

from dataclasses import dataclass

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
