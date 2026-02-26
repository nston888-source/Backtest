#!/usr/bin/env python3
"""
NASDAQ Trading Simulator - Main Entry Point

Simulates NASDAQ-like market data and backtests multiple trading strategies,
generating performance reports and visualizations.

Usage:
    python main.py                          # Run with defaults
    python main.py --symbols AAPL MSFT      # Specific symbols
    python main.py --days 756               # ~3 years of data
    python main.py --capital 50000          # Custom starting capital
    python main.py --seed 42               # Reproducible results
    python main.py --no-charts             # Skip chart generation
"""

import argparse
import os
import sys
import time

from nasdaq_simulator.market import MarketSimulator
from nasdaq_simulator.strategies import get_all_strategies
from nasdaq_simulator.backtest import BacktestEngine
from nasdaq_simulator.visualizer import (
    plot_portfolio_comparison,
    plot_drawdowns,
    plot_strategy_metrics_comparison,
    plot_price_with_signals,
    plot_monthly_returns_heatmap,
)
from nasdaq_simulator.report import generate_text_report, generate_csv_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NASDAQ Trading Simulator - Backtest trading strategies against simulated market data"
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "NFLX"],
        help="Stock symbols to simulate (default: 8 major NASDAQ stocks)",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=504,
        help="Number of trading days to simulate (default: 504, ~2 years)",
    )
    parser.add_argument(
        "--capital",
        type=float,
        default=100_000.0,
        help="Initial capital per strategy (default: $100,000)",
    )
    parser.add_argument(
        "--commission",
        type=float,
        default=0.001,
        help="Commission rate per trade (default: 0.1%%)",
    )
    parser.add_argument(
        "--slippage",
        type=float,
        default=0.0005,
        help="Slippage rate per trade (default: 0.05%%)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducible results",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Output directory for reports and charts (default: output/)",
    )
    parser.add_argument(
        "--no-charts",
        action="store_true",
        help="Skip chart generation (text report only)",
    )
    parser.add_argument(
        "--focus-symbol",
        type=str,
        default=None,
        help="Generate detailed per-strategy charts for this symbol",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 70)
    print("  NASDAQ TRADING SIMULATOR")
    print("=" * 70)
    print(f"  Symbols:     {', '.join(args.symbols)}")
    print(f"  Days:        {args.days} trading days (~{args.days / 252:.1f} years)")
    print(f"  Capital:     ${args.capital:,.2f} per strategy")
    print(f"  Commission:  {args.commission:.2%}")
    print(f"  Slippage:    {args.slippage:.2%}")
    print(f"  Seed:        {args.seed or 'random'}")
    print(f"  Output:      {output_dir}/")
    print("=" * 70)
    print()

    # --- Step 1: Generate Market Data ---
    print("[1/4] Generating simulated market data...")
    start_time = time.time()
    simulator = MarketSimulator(seed=args.seed)
    market_data = simulator.generate_market(
        symbols=args.symbols,
        num_days=args.days,
    )
    elapsed = time.time() - start_time
    print(f"       Generated {len(market_data)} stocks x {args.days} days in {elapsed:.2f}s")
    print()

    # Print sample data for first symbol
    first_symbol = args.symbols[0]
    sample = market_data[first_symbol]
    print(f"  Sample data for {first_symbol}:")
    print(f"  {'Date':<12} {'Open':>10} {'High':>10} {'Low':>10} {'Close':>10} {'Volume':>12}")
    print(f"  {'-' * 66}")
    for _, row in sample.head(5).iterrows():
        print(
            f"  {str(row['Date'])[:10]:<12} "
            f"{row['Open']:>10.2f} {row['High']:>10.2f} "
            f"{row['Low']:>10.2f} {row['Close']:>10.2f} "
            f"{row['Volume']:>12,}"
        )
    print(f"  ... ({len(sample)} total rows)")
    print()

    # --- Step 2: Run Backtests ---
    print("[2/4] Running backtests...")
    start_time = time.time()
    strategies = get_all_strategies()
    engine = BacktestEngine(
        initial_capital=args.capital,
        commission=args.commission,
        slippage=args.slippage,
    )

    # Store all results: {symbol: {strategy_name: BacktestResult}}
    all_results: dict[str, dict] = {}
    total_backtests = len(args.symbols) * len(strategies)
    completed = 0

    for symbol in args.symbols:
        data = market_data[symbol].set_index("Date")
        symbol_results = {}

        for strategy in strategies:
            result = engine.run(strategy, data, symbol=symbol)
            symbol_results[strategy.name] = result
            completed += 1

            if completed % 10 == 0 or completed == total_backtests:
                print(f"       Progress: {completed}/{total_backtests} backtests completed")

        all_results[symbol] = symbol_results

    elapsed = time.time() - start_time
    print(f"       Completed {total_backtests} backtests in {elapsed:.2f}s")
    print()

    # --- Step 3: Generate Reports ---
    print("[3/4] Generating reports...")

    for symbol in args.symbols:
        report = generate_text_report(all_results[symbol], symbol, output_dir)
        if symbol == first_symbol:
            print()
            print(report)
            print()

    csv_path = generate_csv_summary(all_results, output_dir)
    print(f"       CSV summary saved to: {csv_path}")
    print()

    # --- Step 4: Generate Charts ---
    if not args.no_charts:
        print("[4/4] Generating charts...")
        chart_count = 0

        for symbol in args.symbols:
            path = plot_portfolio_comparison(all_results[symbol], symbol, output_dir)
            chart_count += 1
            print(f"       Saved: {path}")

            path = plot_drawdowns(all_results[symbol], symbol, output_dir)
            chart_count += 1
            print(f"       Saved: {path}")

            path = plot_strategy_metrics_comparison(all_results[symbol], symbol, output_dir)
            chart_count += 1
            print(f"       Saved: {path}")

        # Detailed charts for focus symbol or first symbol
        focus = args.focus_symbol or first_symbol
        if focus in all_results:
            data = market_data[focus].set_index("Date")
            for strategy_name, result in all_results[focus].items():
                path = plot_price_with_signals(data, result, focus, output_dir)
                chart_count += 1
                print(f"       Saved: {path}")

                path = plot_monthly_returns_heatmap(result, focus, output_dir)
                if path:
                    chart_count += 1
                    print(f"       Saved: {path}")

        print(f"       Generated {chart_count} charts total")
    else:
        print("[4/4] Chart generation skipped (--no-charts)")

    print()
    print("=" * 70)
    print("  SIMULATION COMPLETE")
    print(f"  Results saved to: {output_dir}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
