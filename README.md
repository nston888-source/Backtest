# NASDAQ Trading Simulator

A comprehensive backtesting framework that simulates NASDAQ-like market data and evaluates multiple trading strategies with detailed performance metrics and visualizations.

## Features

### Market Simulation
- **Geometric Brownian Motion** with regime switching (bull/bear/sideways markets)
- **Volatility clustering** (GARCH-like effects) for realistic price behavior
- **Correlated multi-stock generation** simulating 8 major NASDAQ stocks
- **Realistic OHLCV data** with intraday price ranges and volume patterns

### Trading Strategies
| Strategy | Description |
|----------|-------------|
| **Buy & Hold** | Benchmark strategy - buy on day 1, hold forever |
| **MA Crossover** | Golden/death cross using 20/50-day moving averages |
| **RSI** | Buy oversold (RSI < 30), sell overbought (RSI > 70) |
| **Mean Reversion** | Trade z-score deviations from 20-day moving average |
| **Momentum** | Follow trends using 20-day rate of change |
| **Bollinger Bands** | Buy at lower band, sell at upper band |
| **MACD** | Trade MACD/signal line crossovers (12/26/9) |

### Performance Metrics
- Total & annualized returns
- Sharpe, Sortino, and Calmar ratios
- Maximum drawdown & duration
- Win rate, profit factor
- Per-trade P&L analysis
- Average holding period

### Visualizations
- Portfolio value comparison across strategies
- Drawdown curves
- Strategy metrics bar charts
- Price charts with buy/sell signal markers
- Monthly returns heatmaps

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage
```bash
# Run with default settings (8 stocks, 2 years, $100k capital)
python main.py

# Reproducible results with a fixed seed
python main.py --seed 42
```

### Custom Parameters
```bash
# Specific stocks with 3 years of data
python main.py --symbols AAPL MSFT NVDA --days 756

# Lower starting capital with higher commission
python main.py --capital 25000 --commission 0.005

# Text report only (no charts)
python main.py --no-charts

# Detailed charts for a specific stock
python main.py --focus-symbol TSLA
```

### Command-Line Options
| Option | Default | Description |
|--------|---------|-------------|
| `--symbols` | 8 NASDAQ stocks | Stock symbols to simulate |
| `--days` | 504 (~2 years) | Trading days to simulate |
| `--capital` | $100,000 | Initial capital per strategy |
| `--commission` | 0.1% | Commission rate per trade |
| `--slippage` | 0.05% | Slippage rate per trade |
| `--seed` | random | Random seed for reproducibility |
| `--output-dir` | `output/` | Output directory |
| `--no-charts` | false | Skip chart generation |
| `--focus-symbol` | first symbol | Symbol for detailed charts |

## Output

All results are saved to the `output/` directory:

```
output/
├── report_AAPL.txt              # Detailed text report per symbol
├── report_MSFT.txt
├── ...
├── backtest_summary.csv          # CSV with all metrics
├── portfolio_comparison_AAPL.png # Portfolio value comparison
├── drawdowns_AAPL.png           # Drawdown curves
├── metrics_comparison_AAPL.png  # Bar chart of key metrics
├── signals_AAPL_*.png           # Price + signals per strategy
└── monthly_returns_AAPL_*.png   # Monthly returns heatmap
```

## Project Structure

```
├── main.py                      # Entry point & CLI
├── requirements.txt             # Python dependencies
├── nasdaq_simulator/
│   ├── __init__.py
│   ├── market.py               # Market data simulation engine
│   ├── strategies.py           # Trading strategy implementations
│   ├── backtest.py             # Backtesting engine & metrics
│   ├── visualizer.py           # Chart generation
│   └── report.py               # Text & CSV report generation
└── output/                      # Generated reports & charts
```

## Extending

### Adding a New Strategy

Create a new class that extends `BaseStrategy`:

```python
from nasdaq_simulator.strategies import BaseStrategy, Signal

class MyStrategy(BaseStrategy):
    @property
    def name(self) -> str:
        return "My Custom Strategy"

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        signals = pd.Series(Signal.HOLD, index=data.index)
        # Your logic here...
        return signals
```

Then add it to the `get_all_strategies()` list in `strategies.py`.
