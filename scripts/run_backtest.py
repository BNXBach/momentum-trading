from pathlib import Path

import pandas as pd
import numpy as np


from momentum.backtest import BacktestConfig, run_backtest
from momentum.data_loader import (
    attach_stocknames_info,
    create_return_matrix,
    create_value_matrix,
    load_monthly_data,
    load_stocknames,
    load_delisting_data,
    apply_delisting_returns,
    create_listing_date_series,
)
from momentum.metrics import summarize_returns

DATA_PATH = Path("data/processed/projet_bach-development-20618.parquet")
STOCKNAMES_PATH = Path("data/processed/projet_bach-development-20957.parquet")
DELIST_PATH = Path("data/processed/projet_bach-development-21428.parquet")
#OUTPUT_DIR = Path("reports/tables")
#OUTPUT_DIR = Path("reports/tables_delisting_adjusted")
# OUTPUT_DIR = Path("reports/tables_1963_onward")
# OUTPUT_DIR = Path("reports/tables_1963_long_only")
# OUTPUT_DIR = Path("reports/tables_1963_smoothed")
# OUTPUT_DIR = Path("reports/tables_1963_age")
# OUTPUT_DIR = Path("reports/tables_1963_age_strategies")
OUTPUT_DIR = Path("reports/tables_1963_turnover_corrected")

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading monthly data...")
    df = load_monthly_data(DATA_PATH)

    print("Loading stocknames...")
    stocknames = load_stocknames(STOCKNAMES_PATH)
    listing_dates = create_listing_date_series(stocknames)

    print("Securities with listing dates:", len(listing_dates))

    print("Attaching share codes...")
    df = attach_stocknames_info(df, stocknames)

    print("Loading delisting records...")
    delisting = load_delisting_data(DELIST_PATH)

    print("Applying delisting return adjustment...")
    df, delist_audit = apply_delisting_returns(df, delisting)

    print("Delisting adjustment audit:")
    for key, count in delist_audit.items():
        print(f"  {key}: {count:,}")

    # Delisting month of each non-active security.
    delist_month_by_asset = (
        delisting.loc[delisting["MDLSTCD"] != 100]
        .assign(asset_id=lambda x: x["KYPERMNO"].astype(str))
        .set_index("asset_id")["delist_month"]
    )

    print("Non-active securities:", len(delist_month_by_asset))


    print("Creating matrices...")
    returns = create_return_matrix(df)
    price_matrix = create_value_matrix(df, "price")
    shrcd_matrix = create_value_matrix(df, "share_code")
    market_cap_matrix = create_value_matrix(df, "market_cap")

    bid_matrix = create_value_matrix(df, "bid")
    ask_matrix = create_value_matrix(df, "ask")

    relative_spread_matrix = (ask_matrix - bid_matrix).abs() / price_matrix
    relative_spread_matrix = relative_spread_matrix.replace([np.inf, -np.inf], np.nan)
    relative_spread_matrix = relative_spread_matrix.clip(lower=0.0)

    print("Price matrix shape:", price_matrix.shape)
    print("Price matrix date range:", price_matrix.index.min(), "to", price_matrix.index.max())

    price_filter = price_matrix >= 5.0
    common_stock_filter = shrcd_matrix.isin([10, 11])

    eligibility = price_filter & common_stock_filter


    eligible_spreads = relative_spread_matrix.where(eligibility)

    spread_cap = eligible_spreads.stack().quantile(0.99)

    relative_spread_for_cost = relative_spread_matrix.clip(
        lower=0.0,
        upper=spread_cap,
    )

    print("Eligible average relative bid-ask spread:")
    print(eligible_spreads.stack().mean())

    print("Eligible median relative bid-ask spread:")
    print(eligible_spreads.stack().median())

    print("99% spread cap used for transaction costs:")
    print(spread_cap)

    print("Average total stocks with price data per month:")
    print(price_matrix.notna().sum(axis=1).mean())

    print("Average stocks with price >= $5 per month:")
    print(price_filter.sum(axis=1).mean())

    print("Average common stocks, SHRCD 10 or 11, per month:")
    print(common_stock_filter.sum(axis=1).mean())

    print("Average final eligible stocks per month:")
    print(eligibility.sum(axis=1).mean())


    # BACKTEST_START = "2006-01-01"
    # BACKTEST_END = "2009-12-31"

    # returns = returns.loc[BACKTEST_START:BACKTEST_END]
    print("Date range:", returns.index.min(), "to", returns.index.max())
    print("Number of months:", len(returns))
    print("Number of assets:", returns.shape[1])

    cost_scenarios = {
    "fixed_10bps": BacktestConfig(
        transaction_cost_bps=10.0,
        transaction_cost_model="fixed",
    ),
    "fixed_plus_spread": BacktestConfig(
        transaction_cost_bps=10.0,
        transaction_cost_model="fixed_plus_spread",
    ),
    }
    subperiods = {
        "1963_1999": ("1963-06-01", "1999-12-31"),
        "2000_2010": ("2000-01-01", "2010-12-31"),
        "2011_2022": ("2011-01-01", "2022-12-31"),
    }

    core_strategies = [
        "conventional_momentum",
        "time_series_momentum",
        "volatility_adjusted_momentum",
        "volatility_adjusted_rank_weighted_momentum",
        "volatility_adjusted_rank_weighted_momentum_smoothed",
        "volatility_adjusted_rank_weighted_long_only",
        "volatility_adjusted_rank_weighted_long_only_smoothed",
        "volatility_adjusted_rank_weighted_new_stocks",
        "volatility_adjusted_rank_weighted_established_stocks",
        "equal_weighted",
    ]

    core_metrics = [
        "cagr",
        "ann_vol",
        "sharpe",
        "max_drawdown",
    ]
    scenario_core_summaries = {}

    for scenario_name, config in cost_scenarios.items():
        print(f"\nRunning backtest for cost scenario: {scenario_name}")
        print("Transaction cost model:", config.transaction_cost_model)
        print("Fixed transaction cost bps:", config.transaction_cost_bps)

        gross_returns, net_returns, diagnostics = run_backtest(
            returns,
            config,
            eligibility=eligibility,
            market_cap=market_cap_matrix,
            spread=relative_spread_for_cost,
            delist_month_by_asset=delist_month_by_asset,
            start_date="1963-06-01",
            listing_dates=listing_dates,
        )

        print("Summarizing results...")

        gross_summary = summarize_returns(gross_returns)
        net_summary = summarize_returns(net_returns)

        print("\nGross summary:")
        print(gross_summary.round(4))

        print("\nNet summary:")
        print(net_summary.round(4))

        gross_returns.to_csv(OUTPUT_DIR / f"{scenario_name}_gross_returns.csv")
        net_returns.to_csv(OUTPUT_DIR / f"{scenario_name}_net_returns.csv")
        gross_summary.to_csv(OUTPUT_DIR / f"{scenario_name}_gross_summary.csv")
        net_summary.to_csv(OUTPUT_DIR / f"{scenario_name}_net_summary.csv")

        core_net_summary = net_summary.loc[core_strategies, core_metrics]
        scenario_core_summaries[scenario_name] = core_net_summary.copy()

        print(f"\nCore net summary for {scenario_name}:")
        print(core_net_summary.round(4))

        core_net_summary.to_csv(
            OUTPUT_DIR / f"{scenario_name}_core_net_summary.csv"
        )

        diagnostics["turnover"].to_csv(
            OUTPUT_DIR / f"{scenario_name}_turnover.csv"
        )
        # Save monthly portfolio diagnostics for analysis and dashboard.
        diagnostics["diagnostics"].to_csv(
            OUTPUT_DIR / f"{scenario_name}_portfolio_diagnostics.csv"
)

        # Check missing holding-month returns for core strategies.
        portfolio_diag = diagnostics["diagnostics"]

        missing_columns = [
            f"{strategy}_missing_held_returns"
            for strategy in core_strategies
        ]

        print("\nMissing held returns by strategy:")
        print(portfolio_diag[missing_columns].sum().to_string())

        # Measure how much portfolio weight has missing returns.
        missing_weight_summary = pd.DataFrame({
            "avg_monthly_pct": {
                name: portfolio_diag[f"{name}_missing_weight"].mean() * 100
                for name in core_strategies
            },
            "max_monthly_pct": {
                name: portfolio_diag[f"{name}_missing_weight"].max() * 100
                for name in core_strategies
            },
            "months_affected": {
                name: (portfolio_diag[f"{name}_missing_weight"] > 0).sum()
                for name in core_strategies
            },
        })

        print("\nMissing-return portfolio exposure:")
        print(missing_weight_summary.round(3).to_string())

        gross_wealth = (1.0 + gross_returns).cumprod()
        net_wealth = (1.0 + net_returns).cumprod()

        gross_wealth.to_csv(
            OUTPUT_DIR / f"{scenario_name}_gross_wealth.csv"
        )

        net_wealth.to_csv(
            OUTPUT_DIR / f"{scenario_name}_net_wealth.csv"
        )

        subperiod_summaries = []

        for period_name, (start_date, end_date) in subperiods.items():
            period_returns = net_returns.loc[start_date:end_date]

            if period_returns.empty:
                continue

            period_summary = summarize_returns(period_returns)
            period_summary["period"] = period_name

            subperiod_summaries.append(period_summary)

        if subperiod_summaries:
            subperiod_summary = pd.concat(subperiod_summaries)
            subperiod_summary = subperiod_summary.set_index("period", append=True)
            subperiod_summary = subperiod_summary.reorder_levels(["period", "strategy"])

            core_subperiod_summary = subperiod_summary.loc[
                subperiod_summary.index.get_level_values("strategy").isin(core_strategies),
                core_metrics,
            ]

            print(f"\nCore subperiod summary for {scenario_name}:")
            print(core_subperiod_summary.round(4))

            subperiod_summary.to_csv(
                OUTPUT_DIR / f"{scenario_name}_subperiod_summary.csv"
            )

            core_subperiod_summary.to_csv(
                OUTPUT_DIR / f"{scenario_name}_core_subperiod_summary.csv"
            )


    
    if "fixed_10bps" in scenario_core_summaries and "fixed_plus_spread" in scenario_core_summaries:
        fixed_core = scenario_core_summaries["fixed_10bps"]
        spread_core = scenario_core_summaries["fixed_plus_spread"]

        cost_impact = pd.DataFrame(index=fixed_core.index)

        cost_impact["fixed_cagr"] = fixed_core["cagr"]
        cost_impact["spread_cagr"] = spread_core["cagr"]
        cost_impact["cagr_drop"] = spread_core["cagr"] - fixed_core["cagr"]

        cost_impact["fixed_sharpe"] = fixed_core["sharpe"]
        cost_impact["spread_sharpe"] = spread_core["sharpe"]
        cost_impact["sharpe_drop"] = spread_core["sharpe"] - fixed_core["sharpe"]

        cost_impact["fixed_max_drawdown"] = fixed_core["max_drawdown"]
        cost_impact["spread_max_drawdown"] = spread_core["max_drawdown"]

        print("\nTransaction cost impact on core strategies:")
        print(cost_impact.round(4))

        cost_impact.to_csv(
            OUTPUT_DIR / "transaction_cost_impact_core_strategies.csv"
        )
    print("\nDone.")


if __name__ == "__main__":
    main()