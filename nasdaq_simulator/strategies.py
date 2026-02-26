"""
Trading strategies for the NASDAQ simulator.

Each strategy implements the BaseStrategy interface with a `generate_signals` method
that returns buy/sell signals for a given price history.
"""

from abc import ABC, abstractmethod
from enum import Enum

import numpy as np
import pandas as pd


class Signal(Enum):
    """Trading signal types."""

    BUY = 1
    SELL = -1
    HOLD = 0


class BaseStrategy(ABC):
    """Abstract base class for all trading strategies."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable strategy name."""
        ...

    @abstractmethod
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate trading signals for the given price data.

        Args:
            data: DataFrame with at least 'Close' column.

        Returns:
            Series of Signal values indexed like the input data.
        """
        ...


class BuyAndHold(BaseStrategy):
    """
    Buy and Hold strategy: buy on day 1 and hold forever.
    The simplest benchmark strategy.
    """

    @property
    def name(self) -> str:
        return "Buy & Hold"

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        signals = pd.Series(Signal.HOLD, index=data.index)
        signals.iloc[0] = Signal.BUY
        return signals


class MovingAverageCrossover(BaseStrategy):
    """
    Moving Average Crossover strategy.

    Buys when the short-term MA crosses above the long-term MA (golden cross).
    Sells when the short-term MA crosses below the long-term MA (death cross).
    """

    def __init__(self, short_window: int = 20, long_window: int = 50):
        self.short_window = short_window
        self.long_window = long_window

    @property
    def name(self) -> str:
        return f"MA Crossover ({self.short_window}/{self.long_window})"

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["Close"]
        short_ma = close.rolling(window=self.short_window, min_periods=1).mean()
        long_ma = close.rolling(window=self.long_window, min_periods=1).mean()

        signals = pd.Series(Signal.HOLD, index=data.index)

        for i in range(1, len(data)):
            if short_ma.iloc[i] > long_ma.iloc[i] and short_ma.iloc[i - 1] <= long_ma.iloc[i - 1]:
                signals.iloc[i] = Signal.BUY
            elif short_ma.iloc[i] < long_ma.iloc[i] and short_ma.iloc[i - 1] >= long_ma.iloc[i - 1]:
                signals.iloc[i] = Signal.SELL

        return signals


class RSIStrategy(BaseStrategy):
    """
    Relative Strength Index (RSI) strategy.

    Buys when RSI drops below the oversold threshold (default 30).
    Sells when RSI rises above the overbought threshold (default 70).
    """

    def __init__(self, period: int = 14, oversold: float = 30.0, overbought: float = 70.0):
        self.period = period
        self.oversold = oversold
        self.overbought = overbought

    @property
    def name(self) -> str:
        return f"RSI ({self.period}, {self.oversold}/{self.overbought})"

    def _calculate_rsi(self, close: pd.Series) -> pd.Series:
        """Calculate the Relative Strength Index."""
        delta = close.diff()
        gain = delta.where(delta > 0, 0.0)
        loss = (-delta).where(delta < 0, 0.0)

        avg_gain = gain.rolling(window=self.period, min_periods=1).mean()
        avg_loss = loss.rolling(window=self.period, min_periods=1).mean()

        rs = avg_gain / avg_loss.replace(0, np.inf)
        rsi = 100 - (100 / (1 + rs))
        return rsi

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        rsi = self._calculate_rsi(data["Close"])
        signals = pd.Series(Signal.HOLD, index=data.index)

        for i in range(1, len(data)):
            if rsi.iloc[i] < self.oversold and rsi.iloc[i - 1] >= self.oversold:
                signals.iloc[i] = Signal.BUY
            elif rsi.iloc[i] > self.overbought and rsi.iloc[i - 1] <= self.overbought:
                signals.iloc[i] = Signal.SELL

        return signals


class MeanReversion(BaseStrategy):
    """
    Mean Reversion strategy.

    Assumes prices revert to their moving average.
    Buys when price is significantly below the moving average (z-score < -threshold).
    Sells when price is significantly above the moving average (z-score > +threshold).
    """

    def __init__(self, window: int = 20, threshold: float = 2.0):
        self.window = window
        self.threshold = threshold

    @property
    def name(self) -> str:
        return f"Mean Reversion ({self.window}d, ±{self.threshold}σ)"

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["Close"]
        rolling_mean = close.rolling(window=self.window, min_periods=1).mean()
        rolling_std = close.rolling(window=self.window, min_periods=1).std().replace(0, np.inf)

        z_score = (close - rolling_mean) / rolling_std
        signals = pd.Series(Signal.HOLD, index=data.index)

        for i in range(self.window, len(data)):
            if z_score.iloc[i] < -self.threshold:
                signals.iloc[i] = Signal.BUY
            elif z_score.iloc[i] > self.threshold:
                signals.iloc[i] = Signal.SELL

        return signals


class MomentumStrategy(BaseStrategy):
    """
    Momentum strategy.

    Buys stocks that have been going up (positive momentum over lookback period).
    Sells stocks that have been going down (negative momentum).
    Uses rate of change (ROC) as the momentum indicator.
    """

    def __init__(self, lookback: int = 20, threshold: float = 0.05):
        self.lookback = lookback
        self.threshold = threshold

    @property
    def name(self) -> str:
        return f"Momentum ({self.lookback}d, {self.threshold:.0%})"

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["Close"]
        roc = close.pct_change(periods=self.lookback)

        signals = pd.Series(Signal.HOLD, index=data.index)

        for i in range(self.lookback, len(data)):
            if roc.iloc[i] > self.threshold and roc.iloc[i - 1] <= self.threshold:
                signals.iloc[i] = Signal.BUY
            elif roc.iloc[i] < -self.threshold and roc.iloc[i - 1] >= -self.threshold:
                signals.iloc[i] = Signal.SELL

        return signals


class BollingerBands(BaseStrategy):
    """
    Bollinger Bands strategy.

    Buys when price touches the lower band (potential bounce).
    Sells when price touches the upper band (potential reversal).
    """

    def __init__(self, window: int = 20, num_std: float = 2.0):
        self.window = window
        self.num_std = num_std

    @property
    def name(self) -> str:
        return f"Bollinger Bands ({self.window}d, {self.num_std}σ)"

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["Close"]
        rolling_mean = close.rolling(window=self.window, min_periods=1).mean()
        rolling_std = close.rolling(window=self.window, min_periods=1).std().fillna(0)

        upper_band = rolling_mean + self.num_std * rolling_std
        lower_band = rolling_mean - self.num_std * rolling_std

        signals = pd.Series(Signal.HOLD, index=data.index)

        for i in range(self.window, len(data)):
            if close.iloc[i] <= lower_band.iloc[i] and close.iloc[i - 1] > lower_band.iloc[i - 1]:
                signals.iloc[i] = Signal.BUY
            elif close.iloc[i] >= upper_band.iloc[i] and close.iloc[i - 1] < upper_band.iloc[i - 1]:
                signals.iloc[i] = Signal.SELL

        return signals


class MACDStrategy(BaseStrategy):
    """
    MACD (Moving Average Convergence Divergence) strategy.

    Buys when MACD line crosses above signal line.
    Sells when MACD line crosses below signal line.
    """

    def __init__(self, fast: int = 12, slow: int = 26, signal_period: int = 9):
        self.fast = fast
        self.slow = slow
        self.signal_period = signal_period

    @property
    def name(self) -> str:
        return f"MACD ({self.fast}/{self.slow}/{self.signal_period})"

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["Close"]

        ema_fast = close.ewm(span=self.fast, adjust=False).mean()
        ema_slow = close.ewm(span=self.slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=self.signal_period, adjust=False).mean()

        signals = pd.Series(Signal.HOLD, index=data.index)

        for i in range(1, len(data)):
            if macd_line.iloc[i] > signal_line.iloc[i] and macd_line.iloc[i - 1] <= signal_line.iloc[i - 1]:
                signals.iloc[i] = Signal.BUY
            elif macd_line.iloc[i] < signal_line.iloc[i] and macd_line.iloc[i - 1] >= signal_line.iloc[i - 1]:
                signals.iloc[i] = Signal.SELL

        return signals


def get_all_strategies() -> list:
    """Return a list of all available strategy instances with default parameters."""
    return [
        BuyAndHold(),
        MovingAverageCrossover(short_window=20, long_window=50),
        RSIStrategy(period=14, oversold=30, overbought=70),
        MeanReversion(window=20, threshold=2.0),
        MomentumStrategy(lookback=20, threshold=0.05),
        BollingerBands(window=20, num_std=2.0),
        MACDStrategy(fast=12, slow=26, signal_period=9),
    ]
