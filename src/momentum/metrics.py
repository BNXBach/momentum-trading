import numpy as np
import pandas as pd


def annualized_return(returns: pd.Series, periods_per_year: int = 12) -> float:
    returns = returns.dropna()
    if returns.empty:
        return np.nan
    cumulative = (1 + returns).prod()
    years = len(returns) / periods_per_year
    return cumulative ** (1 / years) - 1

def annualized_mean_return(returns: pd.Series, periods_per_year: int = 12) -> float:
    returns = returns.dropna()
    if returns.empty:
        return np.nan
    return returns.mean() * periods_per_year


def annualized_volatility(returns: pd.Series, periods_per_year: int = 12) -> float:
    return returns.dropna().std() * np.sqrt(periods_per_year)


def sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 12,
) -> float:
    excess = returns.dropna() - risk_free_rate / periods_per_year
    vol = excess.std()
    if vol == 0 or np.isnan(vol):
        return np.nan
    return excess.mean() / vol * np.sqrt(periods_per_year)


def sortino_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 12,
) -> float:
    excess = returns.dropna() - risk_free_rate / periods_per_year
    downside = excess[excess < 0]
    downside_vol = downside.std()
    if downside_vol == 0 or np.isnan(downside_vol):
        return np.nan
    return excess.mean() / downside_vol * np.sqrt(periods_per_year)


def max_drawdown(returns: pd.Series) -> float:
    wealth = (1 + returns.dropna()).cumprod()
    running_max = wealth.cummax()
    drawdown = wealth / running_max - 1
    return drawdown.min()


def value_at_risk(returns: pd.Series, level: float = 0.05) -> float:
    return -returns.dropna().quantile(level)


def expected_shortfall(returns: pd.Series, level: float = 0.05) -> float:
    r = returns.dropna()
    cutoff = r.quantile(level)
    return -r[r <= cutoff].mean()


def summarize_returns(returns: pd.DataFrame, periods_per_year: int = 12) -> pd.DataFrame:
    rows = []

    for col in returns.columns:
        r = returns[col].dropna()
        rows.append(
            {
                "strategy": col,
                "ann_mean_return": annualized_mean_return(r, periods_per_year),
                "cagr": annualized_return(r, periods_per_year),
                "ann_vol": annualized_volatility(r, periods_per_year),
                "sharpe": sharpe_ratio(r, periods_per_year=periods_per_year),
                "sortino": sortino_ratio(r, periods_per_year=periods_per_year),
                "skewness": r.skew(),
                "kurtosis": r.kurtosis(),
                "var_95": value_at_risk(r, 0.05),
                "es_95": expected_shortfall(r, 0.05),
                "max_drawdown": max_drawdown(r),
            }
        )

    return pd.DataFrame(rows).set_index("strategy")