"""
Backtesting engine that runs trading strategies against market data
and computes comprehensive performance metrics.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional

from .strategies import BaseStrategy, Signal


@dataclass
class Trade:
    """Represents a single completed trade (buy + sell)."""

    symbol: str
    entry_date: pd.Timestamp
    entry_price: float
    exit_date: pd.Timestamp
    exit_price: float
    shares: int
    pnl: float
    return_pct: float


@dataclass
class PerformanceMetrics:
    """Comprehensive performance metrics for a backtest run."""

    strategy_name: str
    symbol: str
    total_return: float
    annualized_return: float
    volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    max_drawdown_duration: int  # in trading days
    win_rate: float
    profit_factor: float
    total_trades: int
    avg_trade_return: float
    best_trade: float
    worst_trade: float
    avg_holding_period: float  # in trading days
    final_portfolio_value: float
    initial_capital: float
    calmar_ratio: float

    def to_dict(self) -> dict:
        return {
            "Strategy": self.strategy_name,
            "Symbol": self.symbol,
            "Total Return": f"{self.total_return:.2%}",
            "Ann. Return": f"{self.annualized_return:.2%}",
            "Volatility": f"{self.volatility:.2%}",
            "Sharpe Ratio": f"{self.sharpe_ratio:.2f}",
            "Sortino Ratio": f"{self.sortino_ratio:.2f}",
            "Max Drawdown": f"{self.max_drawdown:.2%}",
            "Max DD Duration": f"{self.max_drawdown_duration}d",
            "Win Rate": f"{self.win_rate:.2%}",
            "Profit Factor": f"{self.profit_factor:.2f}",
            "Total Trades": self.total_trades,
            "Avg Trade Return": f"{self.avg_trade_return:.2%}",
            "Best Trade": f"{self.best_trade:.2%}",
            "Worst Trade": f"{self.worst_trade:.2%}",
            "Avg Holding Period": f"{self.avg_holding_period:.1f}d",
            "Final Value": f"${self.final_portfolio_value:,.2f}",
            "Calmar Ratio": f"{self.calmar_ratio:.2f}",
        }


@dataclass
class BacktestResult:
    """Complete results from a single backtest run."""

    metrics: PerformanceMetrics
    portfolio_values: pd.Series
    trades: list
    signals: pd.Series
    daily_returns: pd.Series


class BacktestEngine:
    """
    Runs trading strategies against historical price data and
    computes performance metrics.
    """

    def __init__(
        self,
        initial_capital: float = 100_000.0,
        commission: float = 0.001,  # 0.1% per trade
        slippage: float = 0.0005,  # 0.05% slippage
    ):
        self.initial_capital = initial_capital
        self.commission = commission
        self.slippage = slippage

    def run(
        self,
        strategy: BaseStrategy,
        data: pd.DataFrame,
        symbol: str = "UNKNOWN",
    ) -> BacktestResult:
        """
        Run a backtest of a strategy against price data.

        Args:
            strategy: Trading strategy to test.
            data: Price data with at least 'Close' column.
            symbol: Stock symbol for labeling.

        Returns:
            BacktestResult with all metrics, trades, and portfolio history.
        """
        signals = strategy.generate_signals(data)
        close_prices = data["Close"].values
        n = len(data)

        # Portfolio state
        cash = self.initial_capital
        shares = 0
        portfolio_values = np.zeros(n)
        trades: list[Trade] = []

        # Trade tracking
        entry_price = 0.0
        entry_date = None
        entry_idx = 0

        for i in range(n):
            price = close_prices[i]

            if signals.iloc[i] == Signal.BUY and shares == 0:
                # Buy: use all available cash
                effective_price = price * (1 + self.slippage)
                cost_per_share = effective_price * (1 + self.commission)
                shares = int(cash / cost_per_share)
                if shares > 0:
                    cash -= shares * cost_per_share
                    entry_price = effective_price
                    entry_date = data.index[i] if isinstance(data.index[0], pd.Timestamp) else i
                    entry_idx = i

            elif signals.iloc[i] == Signal.SELL and shares > 0:
                # Sell all shares
                effective_price = price * (1 - self.slippage)
                proceeds = shares * effective_price * (1 - self.commission)
                pnl = proceeds - shares * entry_price * (1 + self.commission)
                return_pct = (effective_price - entry_price) / entry_price

                exit_date = data.index[i] if isinstance(data.index[0], pd.Timestamp) else i

                trades.append(
                    Trade(
                        symbol=symbol,
                        entry_date=entry_date,
                        entry_price=round(entry_price, 2),
                        exit_date=exit_date,
                        exit_price=round(effective_price, 2),
                        shares=shares,
                        pnl=round(pnl, 2),
                        return_pct=round(return_pct, 4),
                    )
                )

                cash += proceeds
                shares = 0

            portfolio_values[i] = cash + shares * price

        portfolio_series = pd.Series(portfolio_values, index=data.index)
        daily_returns = portfolio_series.pct_change().fillna(0)

        metrics = self._calculate_metrics(
            strategy_name=strategy.name,
            symbol=symbol,
            portfolio_values=portfolio_series,
            daily_returns=daily_returns,
            trades=trades,
        )

        return BacktestResult(
            metrics=metrics,
            portfolio_values=portfolio_series,
            trades=trades,
            signals=signals,
            daily_returns=daily_returns,
        )

    def _calculate_metrics(
        self,
        strategy_name: str,
        symbol: str,
        portfolio_values: pd.Series,
        daily_returns: pd.Series,
        trades: list,
    ) -> PerformanceMetrics:
        """Calculate comprehensive performance metrics."""
        final_value = portfolio_values.iloc[-1]
        total_return = (final_value - self.initial_capital) / self.initial_capital

        # Annualized return
        num_years = len(portfolio_values) / 252
        if total_return > -1:
            annualized_return = (1 + total_return) ** (1 / max(num_years, 0.01)) - 1
        else:
            annualized_return = -1.0

        # Volatility (annualized)
        volatility = daily_returns.std() * np.sqrt(252)

        # Sharpe Ratio (assuming risk-free rate of 4%)
        risk_free_rate = 0.04
        excess_return = annualized_return - risk_free_rate
        sharpe_ratio = excess_return / max(volatility, 1e-10)

        # Sortino Ratio
        downside_returns = daily_returns[daily_returns < 0]
        downside_vol = downside_returns.std() * np.sqrt(252) if len(downside_returns) > 0 else 1e-10
        sortino_ratio = excess_return / max(downside_vol, 1e-10)

        # Maximum Drawdown
        cumulative_max = portfolio_values.cummax()
        drawdown = (portfolio_values - cumulative_max) / cumulative_max
        max_drawdown = drawdown.min()

        # Maximum Drawdown Duration
        is_drawdown = drawdown < 0
        max_dd_duration = 0
        current_dd_duration = 0
        for dd in is_drawdown:
            if dd:
                current_dd_duration += 1
                max_dd_duration = max(max_dd_duration, current_dd_duration)
            else:
                current_dd_duration = 0

        # Trade statistics
        if trades:
            trade_returns = [t.return_pct for t in trades]
            winning_trades = [r for r in trade_returns if r > 0]
            losing_trades = [r for r in trade_returns if r <= 0]

            win_rate = len(winning_trades) / len(trade_returns) if trade_returns else 0
            gross_profit = sum(t.pnl for t in trades if t.pnl > 0)
            gross_loss = abs(sum(t.pnl for t in trades if t.pnl <= 0))
            profit_factor = gross_profit / max(gross_loss, 1e-10)
            avg_trade_return = np.mean(trade_returns)
            best_trade = max(trade_returns)
            worst_trade = min(trade_returns)

            # Average holding period
            holding_periods = []
            for t in trades:
                if isinstance(t.entry_date, pd.Timestamp) and isinstance(t.exit_date, pd.Timestamp):
                    holding_periods.append((t.exit_date - t.entry_date).days)
                else:
                    holding_periods.append(0)
            avg_holding = np.mean(holding_periods) if holding_periods else 0
        else:
            win_rate = 0
            profit_factor = 0
            avg_trade_return = 0
            best_trade = 0
            worst_trade = 0
            avg_holding = len(portfolio_values)  # Buy & Hold

        # Calmar Ratio
        calmar_ratio = annualized_return / abs(max_drawdown) if max_drawdown != 0 else 0

        return PerformanceMetrics(
            strategy_name=strategy_name,
            symbol=symbol,
            total_return=total_return,
            annualized_return=annualized_return,
            volatility=volatility,
            sharpe_ratio=sharpe_ratio,
            sortino_ratio=sortino_ratio,
            max_drawdown=max_drawdown,
            max_drawdown_duration=max_dd_duration,
            win_rate=win_rate,
            profit_factor=profit_factor,
            total_trades=len(trades),
            avg_trade_return=avg_trade_return,
            best_trade=best_trade,
            worst_trade=worst_trade,
            avg_holding_period=avg_holding,
            final_portfolio_value=final_value,
            initial_capital=self.initial_capital,
            calmar_ratio=calmar_ratio,
        )
