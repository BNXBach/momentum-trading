import pandas as pd

legs = pd.read_csv("reports/tables/leg_returns.csv", index_col="date", parse_dates=True)

summary = legs.mean().sort_values(ascending=False) * 12
print(summary.round(4))


import pandas as pd
from pathlib import Path

PATH = Path("data/processed/projet_bach-development-20957.parquet")  # change to .csv if needed

if PATH.suffix == ".csv":
    stocknames = pd.read_csv(PATH, nrows=20)
else:
    stocknames = pd.read_parquet(PATH)

print("Shape:", stocknames.shape)
print("Columns:")
print(stocknames.columns.tolist())

print("\nFirst rows:")
print(stocknames.head(20))

print("\nSHRCD values:")
print(stocknames["SHRCD"].value_counts(dropna=False).sort_index())


## equivalent certain (sur des fonctions utilite)
## 