"""
Visualization module for the NASDAQ trading simulator.

Generates charts for portfolio performance, strategy comparison,
drawdowns, and trade analysis.
"""

import os

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server environments

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from typing import Optional

from .backtest import BacktestResult


# Style configuration
plt.style.use("seaborn-v0_8-darkgrid")
COLORS = [
    "#2196F3",  # Blue
    "#4CAF50",  # Green
    "#FF5722",  # Deep Orange
    "#9C27B0",  # Purple
    "#FF9800",  # Orange
    "#00BCD4",  # Cyan
    "#E91E63",  # Pink
    "#795548",  # Brown
]


def plot_portfolio_comparison(
    results: dict,
    symbol: str,
    output_dir: str = "output",
) -> str:
    """
    Plot portfolio value over time for all strategies on a single chart.

    Args:
        results: Dict mapping strategy name -> BacktestResult.
        symbol: Stock symbol being traded.
        output_dir: Directory to save the chart.

    Returns:
        Path to saved figure.
    """
    fig, ax = plt.subplots(figsize=(14, 7))

    for idx, (name, result) in enumerate(results.items()):
        color = COLORS[idx % len(COLORS)]
        ax.plot(
            result.portfolio_values.index,
            result.portfolio_values.values,
            label=f"{name} (${result.metrics.final_portfolio_value:,.0f})",
            color=color,
            linewidth=1.5,
        )

    ax.set_title(f"Portfolio Value Comparison - {symbol}", fontsize=16, fontweight="bold")
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Portfolio Value ($)", fontsize=12)
    ax.legend(loc="upper left", fontsize=9)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))

    if isinstance(result.portfolio_values.index[0], pd.Timestamp):
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.xticks(rotation=45)

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"portfolio_comparison_{symbol}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_drawdowns(
    results: dict,
    symbol: str,
    output_dir: str = "output",
) -> str:
    """
    Plot drawdown curves for all strategies.

    Args:
        results: Dict mapping strategy name -> BacktestResult.
        symbol: Stock symbol being traded.
        output_dir: Directory to save the chart.

    Returns:
        Path to saved figure.
    """
    fig, ax = plt.subplots(figsize=(14, 5))

    for idx, (name, result) in enumerate(results.items()):
        pv = result.portfolio_values
        cummax = pv.cummax()
        drawdown = (pv - cummax) / cummax * 100
        color = COLORS[idx % len(COLORS)]
        ax.fill_between(
            drawdown.index,
            drawdown.values,
            0,
            alpha=0.15,
            color=color,
        )
        ax.plot(drawdown.index, drawdown.values, label=name, color=color, linewidth=1)

    ax.set_title(f"Drawdown Comparison - {symbol}", fontsize=16, fontweight="bold")
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Drawdown (%)", fontsize=12)
    ax.legend(loc="lower left", fontsize=9)

    if isinstance(result.portfolio_values.index[0], pd.Timestamp):
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.xticks(rotation=45)

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"drawdowns_{symbol}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_strategy_metrics_comparison(
    results: dict,
    symbol: str,
    output_dir: str = "output",
) -> str:
    """
    Create a bar chart comparing key metrics across strategies.

    Args:
        results: Dict mapping strategy name -> BacktestResult.
        symbol: Stock symbol.
        output_dir: Directory to save the chart.

    Returns:
        Path to saved figure.
    """
    strategies = list(results.keys())
    metrics_to_plot = {
        "Total Return (%)": [r.metrics.total_return * 100 for r in results.values()],
        "Sharpe Ratio": [r.metrics.sharpe_ratio for r in results.values()],
        "Max Drawdown (%)": [r.metrics.max_drawdown * 100 for r in results.values()],
        "Win Rate (%)": [r.metrics.win_rate * 100 for r in results.values()],
    }

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, (metric_name, values) in enumerate(metrics_to_plot.items()):
        ax = axes[idx]
        colors = [COLORS[i % len(COLORS)] for i in range(len(strategies))]
        bars = ax.barh(strategies, values, color=colors, edgecolor="white", linewidth=0.5)
        ax.set_title(metric_name, fontsize=13, fontweight="bold")
        ax.set_xlabel(metric_name, fontsize=10)

        # Add value labels on bars
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_width() + abs(bar.get_width()) * 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}",
                va="center",
                fontsize=9,
            )

    fig.suptitle(f"Strategy Metrics Comparison - {symbol}", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"metrics_comparison_{symbol}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_price_with_signals(
    data: pd.DataFrame,
    result: BacktestResult,
    symbol: str,
    output_dir: str = "output",
) -> str:
    """
    Plot price chart with buy/sell signal markers for a single strategy.

    Args:
        data: Price data DataFrame.
        result: Backtest result containing signals.
        symbol: Stock symbol.
        output_dir: Directory to save the chart.

    Returns:
        Path to saved figure.
    """
    from .strategies import Signal

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 9), gridspec_kw={"height_ratios": [3, 1]}, sharex=True
    )

    # Price chart
    ax1.plot(data.index, data["Close"], color="#333333", linewidth=1, label="Close Price")

    # Buy signals
    buy_mask = result.signals == Signal.BUY
    if buy_mask.any():
        buy_dates = data.index[buy_mask]
        buy_prices = data["Close"][buy_mask]
        ax1.scatter(buy_dates, buy_prices, marker="^", color="#4CAF50", s=100, zorder=5, label="Buy")

    # Sell signals
    sell_mask = result.signals == Signal.SELL
    if sell_mask.any():
        sell_dates = data.index[sell_mask]
        sell_prices = data["Close"][sell_mask]
        ax1.scatter(sell_dates, sell_prices, marker="v", color="#F44336", s=100, zorder=5, label="Sell")

    ax1.set_title(
        f"{symbol} - {result.metrics.strategy_name}",
        fontsize=16,
        fontweight="bold",
    )
    ax1.set_ylabel("Price ($)", fontsize=12)
    ax1.legend(fontsize=10)

    # Volume chart
    if "Volume" in data.columns:
        ax2.bar(data.index, data["Volume"], color="#90CAF9", alpha=0.7, width=1)
        ax2.set_ylabel("Volume", fontsize=12)
        ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"{x / 1e6:.1f}M"))

    ax2.set_xlabel("Date", fontsize=12)

    if isinstance(data.index[0], pd.Timestamp):
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.xticks(rotation=45)

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    safe_name = result.metrics.strategy_name.replace(" ", "_").replace("/", "-")
    path = os.path.join(output_dir, f"signals_{symbol}_{safe_name}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_monthly_returns_heatmap(
    result: BacktestResult,
    symbol: str,
    output_dir: str = "output",
) -> str:
    """
    Plot a heatmap of monthly returns.

    Args:
        result: Backtest result.
        symbol: Stock symbol.
        output_dir: Directory to save the chart.

    Returns:
        Path to saved figure.
    """
    daily_returns = result.daily_returns.copy()
    if not isinstance(daily_returns.index, pd.DatetimeIndex):
        return ""

    # Resample to monthly returns
    monthly = (1 + daily_returns).resample("ME").prod() - 1
    monthly_df = pd.DataFrame(
        {
            "Year": monthly.index.year,
            "Month": monthly.index.month,
            "Return": monthly.values,
        }
    )

    pivot = monthly_df.pivot_table(index="Year", columns="Month", values="Return")
    pivot.columns = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ][: len(pivot.columns)]

    fig, ax = plt.subplots(figsize=(12, 4))
    im = ax.imshow(pivot.values * 100, cmap="RdYlGn", aspect="auto", vmin=-10, vmax=10)

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, fontsize=10)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=10)

    # Annotate cells
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val * 100:.1f}%", ha="center", va="center", fontsize=8)

    plt.colorbar(im, ax=ax, label="Monthly Return (%)")
    ax.set_title(
        f"Monthly Returns Heatmap - {symbol} ({result.metrics.strategy_name})",
        fontsize=14,
        fontweight="bold",
    )

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    safe_name = result.metrics.strategy_name.replace(" ", "_").replace("/", "-")
    path = os.path.join(output_dir, f"monthly_returns_{symbol}_{safe_name}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path
