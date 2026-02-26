"""
Report generator that produces a comprehensive summary of backtesting results.
"""

import os

import pandas as pd
from typing import Optional

from .backtest import BacktestResult


def generate_text_report(
    results: dict,
    symbol: str,
    output_dir: str = "output",
) -> str:
    """
    Generate a detailed text report comparing all strategies.

    Args:
        results: Dict mapping strategy name -> BacktestResult.
        symbol: Stock symbol.
        output_dir: Directory to save the report.

    Returns:
        The report as a string (also saved to file).
    """
    lines = []
    sep = "=" * 80
    lines.append(sep)
    lines.append(f"  NASDAQ TRADING SIMULATOR - BACKTEST REPORT")
    lines.append(f"  Symbol: {symbol}")
    lines.append(sep)
    lines.append("")

    # Summary table
    lines.append("STRATEGY PERFORMANCE SUMMARY")
    lines.append("-" * 80)

    header = f"{'Strategy':<30} {'Return':>10} {'Sharpe':>8} {'Max DD':>10} {'Trades':>8} {'Win Rate':>10}"
    lines.append(header)
    lines.append("-" * 80)

    for name, result in results.items():
        m = result.metrics
        line = (
            f"{m.strategy_name:<30} "
            f"{m.total_return:>9.2%} "
            f"{m.sharpe_ratio:>8.2f} "
            f"{m.max_drawdown:>9.2%} "
            f"{m.total_trades:>8d} "
            f"{m.win_rate:>9.2%}"
        )
        lines.append(line)

    lines.append("-" * 80)
    lines.append("")

    # Detailed metrics for each strategy
    for name, result in results.items():
        m = result.metrics
        lines.append(f"{'=' * 60}")
        lines.append(f"  {m.strategy_name}")
        lines.append(f"{'=' * 60}")
        lines.append(f"  Initial Capital:      ${m.initial_capital:>14,.2f}")
        lines.append(f"  Final Portfolio Value: ${m.final_portfolio_value:>14,.2f}")
        lines.append(f"  Total Return:          {m.total_return:>14.2%}")
        lines.append(f"  Annualized Return:     {m.annualized_return:>14.2%}")
        lines.append(f"  Volatility (Ann.):     {m.volatility:>14.2%}")
        lines.append(f"  Sharpe Ratio:          {m.sharpe_ratio:>14.2f}")
        lines.append(f"  Sortino Ratio:         {m.sortino_ratio:>14.2f}")
        lines.append(f"  Calmar Ratio:          {m.calmar_ratio:>14.2f}")
        lines.append(f"  Max Drawdown:          {m.max_drawdown:>14.2%}")
        lines.append(f"  Max DD Duration:       {m.max_drawdown_duration:>14d} days")
        lines.append(f"  Total Trades:          {m.total_trades:>14d}")
        lines.append(f"  Win Rate:              {m.win_rate:>14.2%}")
        lines.append(f"  Profit Factor:         {m.profit_factor:>14.2f}")
        lines.append(f"  Avg Trade Return:      {m.avg_trade_return:>14.2%}")
        lines.append(f"  Best Trade:            {m.best_trade:>14.2%}")
        lines.append(f"  Worst Trade:           {m.worst_trade:>14.2%}")
        lines.append(f"  Avg Holding Period:    {m.avg_holding_period:>14.1f} days")
        lines.append("")

        # Trade log
        if result.trades:
            lines.append(f"  Trade Log (first 20 trades):")
            lines.append(f"  {'-' * 56}")
            lines.append(
                f"  {'#':>3} {'Entry Date':>12} {'Entry $':>10} {'Exit Date':>12} "
                f"{'Exit $':>10} {'P&L':>10} {'Return':>8}"
            )
            lines.append(f"  {'-' * 56}")
            for i, t in enumerate(result.trades[:20]):
                entry_str = str(t.entry_date)[:10] if hasattr(t.entry_date, "strftime") else str(t.entry_date)
                exit_str = str(t.exit_date)[:10] if hasattr(t.exit_date, "strftime") else str(t.exit_date)
                lines.append(
                    f"  {i + 1:>3} {entry_str:>12} {t.entry_price:>10.2f} "
                    f"{exit_str:>12} {t.exit_price:>10.2f} "
                    f"{t.pnl:>10.2f} {t.return_pct:>7.2%}"
                )
            if len(result.trades) > 20:
                lines.append(f"  ... and {len(result.trades) - 20} more trades")
            lines.append("")

    # Rankings
    lines.append(sep)
    lines.append("  STRATEGY RANKINGS")
    lines.append(sep)

    sorted_by_return = sorted(results.items(), key=lambda x: x[1].metrics.total_return, reverse=True)
    lines.append("\n  By Total Return:")
    for rank, (name, r) in enumerate(sorted_by_return, 1):
        lines.append(f"    {rank}. {r.metrics.strategy_name:<30} {r.metrics.total_return:>10.2%}")

    sorted_by_sharpe = sorted(results.items(), key=lambda x: x[1].metrics.sharpe_ratio, reverse=True)
    lines.append("\n  By Sharpe Ratio:")
    for rank, (name, r) in enumerate(sorted_by_sharpe, 1):
        lines.append(f"    {rank}. {r.metrics.strategy_name:<30} {r.metrics.sharpe_ratio:>10.2f}")

    sorted_by_dd = sorted(results.items(), key=lambda x: x[1].metrics.max_drawdown, reverse=True)
    lines.append("\n  By Max Drawdown (least negative = best):")
    for rank, (name, r) in enumerate(sorted_by_dd, 1):
        lines.append(f"    {rank}. {r.metrics.strategy_name:<30} {r.metrics.max_drawdown:>10.2%}")

    lines.append("")
    lines.append(sep)

    report = "\n".join(lines)

    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"report_{symbol}.txt")
    with open(path, "w") as f:
        f.write(report)

    return report


def generate_csv_summary(
    all_results: dict,
    output_dir: str = "output",
) -> str:
    """
    Generate a CSV file summarizing metrics across all symbols and strategies.

    Args:
        all_results: Dict mapping symbol -> {strategy_name -> BacktestResult}.
        output_dir: Directory to save the CSV.

    Returns:
        Path to saved CSV file.
    """
    rows = []
    for symbol, strategy_results in all_results.items():
        for name, result in strategy_results.items():
            rows.append(result.metrics.to_dict())

    df = pd.DataFrame(rows)
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "backtest_summary.csv")
    df.to_csv(path, index=False)
    return path
