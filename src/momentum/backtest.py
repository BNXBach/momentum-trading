from dataclasses import dataclass
import numpy as np
import pandas as pd

from momentum.portfolios import (
    compute_turnover,
    equal_weight_weights,
    fresh_momentum_long_only_weights,
    fresh_momentum_weights,
    long_only_quantile_weights,
    long_short_quantile_weights,
    positive_signal_long_only_weights,
    random_long_short_weights,
    split_long_short_legs,
    time_series_weights,
    trend_salience_long_only_weights,
    trend_salience_weights,
    rank_weighted_long_short_weights,
    value_weighted_long_short_weights,
    inverse_volatility_weighted_long_short_weights,
)
from momentum.signals import (
    conventional_momentum_signal,
    time_series_momentum_signal,
    volatility_adjusted_momentum_signal,
    valid_assets,
)


@dataclass
class BacktestConfig:
    lookback_months: int = 12
    skip_months: int = 1
    top_quantile: float = 0.8
    bottom_quantile: float = 0.2
    transaction_cost_bps: float = 10.0
    transaction_cost_model: str = "fixed_plus_spread"
    min_observations: int = 12
    gross_exposure: float = 1.0
    random_seed: int = 42


def portfolio_return(weights: pd.Series, next_returns: pd.Series) -> float:
    aligned_returns = next_returns.reindex(weights.index)
    return float((weights * aligned_returns).sum(skipna=True))

def compute_transaction_cost(
    current_weights: pd.Series,
    previous_weights: pd.Series | None,
    spread: pd.Series | None = None,
    fixed_cost_bps: float = 10.0,
    model: str = "fixed",
) -> float:
    """
    Compute transaction cost for one rebalance.

    fixed:
        fixed bps cost times turnover

    spread:
        half bid-ask spread cost per traded dollar

    fixed_plus_spread:
        fixed cost plus spread cost
    """
    if previous_weights is None:
        previous_weights = pd.Series(0.0, index=current_weights.index)

    all_assets = current_weights.index.union(previous_weights.index)

    current = current_weights.reindex(all_assets).fillna(0.0)
    previous = previous_weights.reindex(all_assets).fillna(0.0)

    trades = (current - previous).abs()
    turnover = trades.sum()

    fixed_cost_rate = fixed_cost_bps / 10_000.0
    fixed_cost = fixed_cost_rate * turnover

    if model == "fixed":
        return fixed_cost

    if spread is None:
        return fixed_cost

    spread = spread.reindex(all_assets)

    # Treat spread as a relative bid-ask spread.
    # One-way trading cost is approximately half the spread.
    spread_cost_per_asset = 0.5 * spread

    spread_cost_per_asset = spread_cost_per_asset.replace([np.inf, -np.inf], np.nan)
    spread_cost_per_asset = spread_cost_per_asset.fillna(0.0)
    spread_cost_per_asset = spread_cost_per_asset.clip(lower=0.0)

    spread_cost = (trades * spread_cost_per_asset).sum()

    if model == "spread":
        return spread_cost

    if model == "fixed_plus_spread":
        return fixed_cost + spread_cost

    raise ValueError(f"Unknown transaction cost model: {model}")



def run_backtest(
    returns: pd.DataFrame,
    config: BacktestConfig | None = None,
    eligibility: pd.DataFrame | None = None,
    market_cap: pd.DataFrame | None = None,
    spread: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """
    Run monthly rolling-window backtest.

    Parameters
    ----------
    returns:
        Date x asset return matrix.
    config:
        Backtest parameters.

    Returns
    -------
    gross_returns:
        Strategy gross returns.
    net_returns:
        Strategy net returns after transaction costs.
    weights_history:
        Dictionary of date x asset weights for each strategy.
    """
    if config is None:
        config = BacktestConfig()

    returns = returns.sort_index()


    if eligibility is not None:
        eligibility = eligibility.sort_index()
        eligibility = eligibility.reindex(
            index=returns.index,
            columns=returns.columns,
        ).fillna(False)
        eligibility = eligibility.astype(bool)

    if market_cap is not None:
        market_cap = market_cap.sort_index()
        market_cap = market_cap.reindex(
            index=returns.index,
            columns=returns.columns,
    )

    if spread is not None:
        spread = spread.sort_index()
        spread = spread.reindex(
            index=returns.index,
            columns=returns.columns,
    )

    strategies = [
    # Main four long-short momentum frameworks
    "conventional_momentum",
    "time_series_momentum",
    "trend_salience",
    "fresh_momentum",
    "conventional_momentum_rank_weighted",
    "volatility_adjusted_momentum",
    "volatility_adjusted_rank_weighted_momentum",
    "conventional_momentum_value_weighted",
    "conventional_momentum_inverse_vol_weighted",

    # Long-only versions
    "conventional_winners_only",
    "tsmom_long_only",
    "trend_salience_winners_only",
    "fresh_winners_only",

    # Controls
    "equal_weighted",
    "random_long_short",
    "oracle_max_return",
]

    gross_records = []
    net_records = []
    turnover_records = []
    diagnostic_records = []
    leg_records = []
    previous_weights: dict[str, pd.Series | None] = {name: None for name in strategies}
    # weights_history_records: dict[str, list[pd.Series]] = {name: [] for name in strategies}

    
    start_i = config.lookback_months + config.skip_months

    rng = np.random.default_rng(config.random_seed)

    for i in range(start_i, len(returns)):
        formation_end = i - config.skip_months
        formation_start = formation_end - config.lookback_months

        formation_window = returns.iloc[formation_start:formation_end]
        next_month_returns = returns.iloc[i]
        date = returns.index[i]

        assets = valid_assets(formation_window, min_observations=config.min_observations)
        if eligibility is not None:
            # Use the last month of the formation window.
            # With skip_months = 1, this is t-2.
            eligibility_date_position = formation_end - 1
            eligible_row = eligibility.iloc[eligibility_date_position]

            eligible_assets = eligible_row[eligible_row].index
            assets = assets.intersection(eligible_assets)


        formation_window = formation_window[assets]
        next_month_returns = next_month_returns.reindex(assets)

        if market_cap is not None:
            size_for_weights = market_cap.iloc[formation_end - 1].reindex(assets)
        else:
            size_for_weights = pd.Series(1.0, index=assets)

        if spread is not None:
            spread_for_cost = spread.iloc[formation_end - 1]
        else:
            spread_for_cost = None

        if len(assets) == 0:
            continue

        eligible_asset_count = len(assets)
        conventional_signal = conventional_momentum_signal(formation_window)
        tsmom_signal = time_series_momentum_signal(formation_window)
        vol_adj_signal = volatility_adjusted_momentum_signal(formation_window)
        past_volatility = formation_window.std(skipna=True)

        weights = {
        # Main four long-short frameworks
        "conventional_momentum": long_short_quantile_weights(
            conventional_signal,
            top_quantile=config.top_quantile,
            bottom_quantile=config.bottom_quantile,
            gross_exposure=config.gross_exposure,
        ),
        "conventional_momentum_rank_weighted": rank_weighted_long_short_weights(
            conventional_signal,
            top_quantile=config.top_quantile,
            bottom_quantile=config.bottom_quantile,
            gross_exposure=config.gross_exposure,
        ),
        "volatility_adjusted_momentum": long_short_quantile_weights(
            vol_adj_signal,
            top_quantile=config.top_quantile,
            bottom_quantile=config.bottom_quantile,
            gross_exposure=config.gross_exposure,
        ),
        "volatility_adjusted_rank_weighted_momentum": rank_weighted_long_short_weights(
            vol_adj_signal,
            top_quantile=config.top_quantile,
            bottom_quantile=config.bottom_quantile,
            gross_exposure=config.gross_exposure,
        ),
        "conventional_momentum_value_weighted": value_weighted_long_short_weights(
            conventional_signal,
            size_for_weights,
            top_quantile=config.top_quantile,
            bottom_quantile=config.bottom_quantile,
            gross_exposure=config.gross_exposure,
        ),
        "conventional_momentum_inverse_vol_weighted": inverse_volatility_weighted_long_short_weights(
            conventional_signal,
            past_volatility,
            top_quantile=config.top_quantile,
            bottom_quantile=config.bottom_quantile,
            gross_exposure=config.gross_exposure,
        ),
        "time_series_momentum": time_series_weights(
            tsmom_signal,
            gross_exposure=config.gross_exposure,
        ),
        "trend_salience": trend_salience_weights(
            formation_window,
            top_quantile=config.top_quantile,
            bottom_quantile=config.bottom_quantile,
            gross_exposure=config.gross_exposure,
        ),
        "fresh_momentum": fresh_momentum_weights(
            formation_window,
            top_quantile=config.top_quantile,
            bottom_quantile=config.bottom_quantile,
            gross_exposure=config.gross_exposure,
            fallback_to_rank=True,
            min_leg_size=10,
        ),

        # Long-only versions
        "conventional_winners_only": long_only_quantile_weights(
            conventional_signal,
            top_quantile=config.top_quantile,
            gross_exposure=config.gross_exposure,
        ),
        "tsmom_long_only": positive_signal_long_only_weights(
            tsmom_signal,
            gross_exposure=config.gross_exposure,
        ),
        "trend_salience_winners_only": trend_salience_long_only_weights(
            formation_window,
            top_quantile=config.top_quantile,
            gross_exposure=config.gross_exposure,
        ),
        "fresh_winners_only": fresh_momentum_long_only_weights(
            formation_window,
            top_quantile=config.top_quantile,
            bottom_quantile=config.bottom_quantile,
            gross_exposure=config.gross_exposure,
            fallback_to_rank=True,
            min_leg_size=10,
        ),

        # Controls
        "equal_weighted": equal_weight_weights(assets),
        "random_long_short": random_long_short_weights(
            assets,
            top_fraction=1.0 - config.top_quantile,
            bottom_fraction=config.bottom_quantile,
            gross_exposure=config.gross_exposure,
            rng=rng,
        ),
    }
        # Oracle benchmark: uses next month return, so this is NOT tradable.
        # It is only an upper-bound comparison.
        weights["oracle_max_return"] = long_short_quantile_weights(
            next_month_returns,
            top_quantile=config.top_quantile,
            bottom_quantile=config.bottom_quantile,
            gross_exposure=config.gross_exposure,
        )


        gross_row = {"date": date}
        net_row = {"date": date}
        turnover_row = {"date": date}
        leg_row = {"date": date}
        diagnostic_row = {"date": date}
        diagnostic_row["eligible_asset_count"] = eligible_asset_count
        for name in strategies:
            w = weights[name]
            gross_ret = portfolio_return(w, next_month_returns)
            turnover = compute_turnover(w, previous_weights[name])
            transaction_cost = compute_transaction_cost(
                current_weights=w,
                previous_weights=previous_weights[name],
                spread=spread_for_cost,
                fixed_cost_bps=config.transaction_cost_bps,
                model=config.transaction_cost_model,
            )

            net_ret = gross_ret - transaction_cost

            gross_row[name] = gross_ret
            net_row[name] = net_ret
            turnover_row[name] = turnover

            long_weights, short_weights = split_long_short_legs(w)

            long_leg_ret = portfolio_return(long_weights, next_month_returns) if len(long_weights) > 0 else np.nan
            short_leg_ret = portfolio_return(short_weights, next_month_returns) if len(short_weights) > 0 else np.nan

            leg_row[f"{name}_long_leg"] = long_leg_ret
            leg_row[f"{name}_short_leg"] = short_leg_ret

            diagnostic_row[f"{name}_long_count"] = int((w > 0).sum())
            diagnostic_row[f"{name}_short_count"] = int((w < 0).sum())
            diagnostic_row[f"{name}_gross_exposure"] = float(w.abs().sum())
            diagnostic_row[f"{name}_net_exposure"] = float(w.sum())

            previous_weights[name] = w

        gross_records.append(gross_row)
        net_records.append(net_row)
        turnover_records.append(turnover_row)
        leg_records.append(leg_row)
        diagnostic_records.append(diagnostic_row)

    gross_returns = pd.DataFrame(gross_records).set_index("date")
    net_returns = pd.DataFrame(net_records).set_index("date")
    turnover = pd.DataFrame(turnover_records).set_index("date")
    leg_returns = pd.DataFrame(leg_records).set_index("date")
    diagnostics = pd.DataFrame(diagnostic_records).set_index("date")

    # weights_history = {}
    # for name, records in weights_history_records.items():
    #     weights_history[name] = pd.DataFrame(records)

    # return gross_returns, net_returns, {"weights": weights_history, "turnover": turnover}
    diagnostics = pd.DataFrame(diagnostic_records).set_index("date")
    return gross_returns, net_returns, {
    "turnover": turnover,
    "leg_returns": leg_returns,
    "diagnostics": diagnostics,
}