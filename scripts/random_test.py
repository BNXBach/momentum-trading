
import pandas as pd
import numpy as np

folder = "reports/tables_1963_turnover_corrected"

def load(scenario, suffix):
    return pd.read_csv(
        f"{folder}/{scenario}_{suffix}.csv",
        index_col=0,
        parse_dates=True,
    )

fixed_gross = load("fixed_10bps", "gross_returns")
fixed_net = load("fixed_10bps", "net_returns")

spread_gross = load("fixed_plus_spread", "gross_returns")
spread_net = load("fixed_plus_spread", "net_returns")

# 1. Date consistency
assert fixed_net.index.equals(spread_net.index)
assert len(fixed_net) == 715
print("First observation:", fixed_net.index.min())
print("Last observation:", fixed_net.index.max())
print("Number of months:", len(fixed_net))

assert fixed_net.index.min().to_period("M") == pd.Period("1963-06")
assert fixed_net.index.max().to_period("M") == pd.Period("2022-12")
print("1. Date consistency: PASS")

# 2. Gross returns must match
gross_diff = (fixed_gross - spread_gross).abs().max().max()
assert gross_diff < 1e-12
print(f"2. Gross-return consistency: PASS ({gross_diff:.2e})")

# 3. Transaction costs cannot increase returns
fixed_costs = fixed_gross - fixed_net
spread_costs = spread_gross - spread_net

assert fixed_costs.min().min() >= -1e-12
assert spread_costs.min().min() >= -1e-12
print("3. Nonnegative transaction costs: PASS")

# 4. Adding spread costs cannot improve monthly returns
difference = fixed_net - spread_net
assert difference.min().min() >= -1e-12
print("4. Spread-cost consistency: PASS")

print("\nAll final consistency checks passed.")