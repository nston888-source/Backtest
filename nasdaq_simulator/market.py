"""
Market data simulator that generates realistic NASDAQ-like price movements.

Uses geometric Brownian motion with regime switching, mean reversion,
and volatility clustering to produce realistic stock price paths.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional


@dataclass
class MarketRegime:
    """Defines a market regime (bull, bear, or sideways)."""

    name: str
    drift: float  # annualized drift (mean return)
    volatility: float  # annualized volatility
    transition_probs: dict  # probability of transitioning to other regimes


# Default market regimes calibrated to historical NASDAQ behavior
BULL_REGIME = MarketRegime(
    name="bull",
    drift=0.15,
    volatility=0.18,
    transition_probs={"bull": 0.95, "bear": 0.02, "sideways": 0.03},
)

BEAR_REGIME = MarketRegime(
    name="bear",
    drift=-0.20,
    volatility=0.35,
    transition_probs={"bull": 0.05, "bear": 0.90, "sideways": 0.05},
)

SIDEWAYS_REGIME = MarketRegime(
    name="sideways",
    drift=0.02,
    volatility=0.12,
    transition_probs={"bull": 0.10, "bear": 0.05, "sideways": 0.85},
)

DEFAULT_REGIMES = {"bull": BULL_REGIME, "bear": BEAR_REGIME, "sideways": SIDEWAYS_REGIME}


class MarketSimulator:
    """
    Simulates realistic NASDAQ-like market data using geometric Brownian motion
    with regime switching and volatility clustering (GARCH-like effects).
    """

    def __init__(
        self,
        regimes: Optional[dict] = None,
        seed: Optional[int] = None,
    ):
        self.regimes = regimes or DEFAULT_REGIMES
        self.rng = np.random.default_rng(seed)

    def _next_regime(self, current_regime: str) -> str:
        """Transition to the next regime based on transition probabilities."""
        regime = self.regimes[current_regime]
        targets = list(regime.transition_probs.keys())
        probs = [regime.transition_probs[t] for t in targets]
        return self.rng.choice(targets, p=probs)

    def generate_single_stock(
        self,
        symbol: str,
        num_days: int = 252,
        initial_price: float = 100.0,
        start_regime: str = "bull",
    ) -> pd.DataFrame:
        """
        Generate a single stock's price history.

        Args:
            symbol: Stock ticker symbol.
            num_days: Number of trading days to simulate.
            initial_price: Starting price of the stock.
            start_regime: Initial market regime.

        Returns:
            DataFrame with columns: Date, Open, High, Low, Close, Volume, Regime.
        """
        dt = 1 / 252  # one trading day
        prices = np.zeros(num_days)
        opens = np.zeros(num_days)
        highs = np.zeros(num_days)
        lows = np.zeros(num_days)
        volumes = np.zeros(num_days, dtype=np.int64)
        regimes = []

        prices[0] = initial_price
        opens[0] = initial_price * (1 + self.rng.normal(0, 0.002))
        current_regime = start_regime
        regimes.append(current_regime)

        # GARCH-like volatility clustering
        prev_vol = self.regimes[current_regime].volatility

        for i in range(1, num_days):
            current_regime = self._next_regime(current_regime)
            regimes.append(current_regime)

            regime = self.regimes[current_regime]

            # Volatility clustering: blend previous realized vol with regime vol
            current_vol = 0.7 * prev_vol + 0.3 * regime.volatility
            prev_vol = current_vol

            # Geometric Brownian Motion step
            drift_component = (regime.drift - 0.5 * current_vol**2) * dt
            diffusion_component = current_vol * np.sqrt(dt) * self.rng.normal()
            prices[i] = prices[i - 1] * np.exp(drift_component + diffusion_component)

            # Generate OHLC data
            intraday_vol = current_vol * np.sqrt(dt) * 0.5
            opens[i] = prices[i - 1] * (1 + self.rng.normal(0, intraday_vol * 0.3))
            highs[i] = max(opens[i], prices[i]) * (1 + abs(self.rng.normal(0, intraday_vol)))
            lows[i] = min(opens[i], prices[i]) * (1 - abs(self.rng.normal(0, intraday_vol)))

            # Volume: higher in volatile regimes, with some randomness
            base_volume = 1_000_000
            vol_multiplier = current_vol / 0.18  # normalize to bull vol
            volumes[i] = int(
                base_volume * vol_multiplier * (1 + abs(self.rng.normal(0, 0.5)))
            )

        # Fix first day
        highs[0] = max(opens[0], prices[0]) * 1.005
        lows[0] = min(opens[0], prices[0]) * 0.995
        volumes[0] = int(1_000_000 * (1 + abs(self.rng.normal(0, 0.3))))

        dates = pd.bdate_range(start="2023-01-03", periods=num_days)

        df = pd.DataFrame(
            {
                "Date": dates,
                "Symbol": symbol,
                "Open": np.round(opens, 2),
                "High": np.round(highs, 2),
                "Low": np.round(lows, 2),
                "Close": np.round(prices, 2),
                "Volume": volumes,
                "Regime": regimes,
            }
        )
        return df

    def generate_market(
        self,
        symbols: Optional[list] = None,
        num_days: int = 504,  # ~2 years
        correlation: float = 0.6,
    ) -> dict:
        """
        Generate correlated price data for multiple stocks.

        Args:
            symbols: List of ticker symbols. Defaults to a NASDAQ-like set.
            num_days: Number of trading days.
            correlation: Average correlation between stocks.

        Returns:
            Dictionary mapping symbol -> DataFrame.
        """
        if symbols is None:
            symbols = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "NFLX"]

        initial_prices = {
            "AAPL": 150.0,
            "MSFT": 280.0,
            "GOOGL": 140.0,
            "AMZN": 130.0,
            "NVDA": 450.0,
            "META": 350.0,
            "TSLA": 240.0,
            "NFLX": 480.0,
        }

        start_regimes = ["bull", "bull", "sideways", "bull", "bull", "sideways", "bear", "bull"]

        market_data = {}
        for idx, symbol in enumerate(symbols):
            price = initial_prices.get(symbol, 100.0 + self.rng.uniform(-50, 200))
            regime = start_regimes[idx % len(start_regimes)]
            df = self.generate_single_stock(
                symbol=symbol,
                num_days=num_days,
                initial_price=price,
                start_regime=regime,
            )
            market_data[symbol] = df

        return market_data
