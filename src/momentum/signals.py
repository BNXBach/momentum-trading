import numpy as np
import pandas as pd


def cumulative_return(window_returns: pd.DataFrame) -> pd.Series:
    """
    Compute cumulative simple return for each asset over a window.
    """
    return (1.0 + window_returns).prod(skipna=False) - 1.0


def conventional_momentum_signal(window_returns: pd.DataFrame) -> pd.Series:
    """
    Cross-sectional momentum:
    rank assets by their cumulative return over the past 12 months.
    Higher score = stronger winner.
    """
    return cumulative_return(window_returns)


def time_series_momentum_signal(window_returns: pd.DataFrame) -> pd.Series:
    """
    Time-series momentum:
    use each asset's own past cumulative return.
    Positive means long, negative means short.
    """
    return cumulative_return(window_returns)





def fresh_momentum_signal(window_returns: pd.DataFrame) -> pd.Series:
    """
    Simplified Fresh Momentum:
    compare recent 6-month momentum to previous 6-month momentum.

    Fresh winner: strong recent 6m return after weak previous 6m return.
    Fresh loser: weak recent 6m return after strong previous 6m return.
    """
    previous_6m = cumulative_return(window_returns.iloc[:6])
    recent_6m = cumulative_return(window_returns.iloc[6:])

    signal = recent_6m - previous_6m

    return signal


def volatility_adjusted_momentum_signal(
    window_returns: pd.DataFrame,
    min_volatility: float = 1e-6,
) -> pd.Series:
    """
    Volatility-adjusted momentum signal.

    Signal:
        past cumulative return / past return volatility

    A stock with high past return but very high volatility receives
    a lower score than a stock with similar return and lower volatility.
    """
    past_return = cumulative_return(window_returns)
    past_volatility = window_returns.std(skipna=True)

    signal = past_return / past_volatility

    signal = signal.replace([np.inf, -np.inf], np.nan)
    signal = signal.where(past_volatility > min_volatility)

    return signal


def valid_assets(window_returns: pd.DataFrame, min_observations: int = 12) -> pd.Index:
    """
    Keep assets with enough valid observations in the formation window.
    """
    counts = window_returns.notna().sum()
    return counts[counts >= min_observations].index

## juin 1963 temps debut investisment
## effet des nouvelles actions/anciennes actions
## delisting effect
## taille du portefeuille