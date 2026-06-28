# Momentum Trading Frameworks

This project compares multiple momentum trading frameworks using monthly asset-level data.

## Frameworks

1. Conventional cross-sectional momentum
2. Time-series momentum
3. Trend salience momentum
4. Fresh momentum

## Backtest design

- Formation window: 12 months
- Holding period: 1 month
- Rebalancing: monthly
- Short positions: allowed
- Weighting: equal-weighted by default
- Transaction costs: fixed cost assumption in version 1

## Benchmarks

- Equal-weighted monthly rebalanced portfolio
- Buy-and-hold equal-weighted portfolio
- Oracle max-return portfolio, used only as an upper-bound reference

## Metrics

- Annualized return
- Volatility
- Sharpe ratio
- Sortino ratio
- Skewness
- Kurtosis
- Value-at-Risk
- Expected Shortfall
- Maximum drawdown
- Turnover
- Net return after transaction costs

## Data

Large raw datasets should be stored locally under:

```text
data/raw/