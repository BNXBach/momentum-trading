from pathlib import Path

import pandas as pd

from momentum.data_loader import (
    attach_stocknames_info,
    load_monthly_data,
    load_stocknames,
)


MONTHLY_PATH = Path("data/processed/projet_bach-development-20618.parquet")
STOCKNAMES_PATH = Path("data/processed/projet_bach-development-20957.parquet")  # change to .csv if needed




def main() -> None:
    print("Loading monthly data...")
    monthly = load_monthly_data(MONTHLY_PATH)

    print("Loading stocknames...")
    stocknames = load_stocknames(STOCKNAMES_PATH)

    print("Monthly shape:", monthly.shape)
    print("Stocknames shape:", stocknames.shape)

    print("\nMonthly columns:")
    print(monthly.columns.tolist())

    print("\nStocknames columns:")
    print(stocknames.columns.tolist())

    print("\nSHRCD counts:")
    print(stocknames["SHRCD"].value_counts(dropna=False).sort_index())

    print("\nMonthly date range:")
    print(monthly["date"].min(), "to", monthly["date"].max())

    print("\nStocknames name date range:")
    print(stocknames["NAMEDT"].min(), "to", stocknames["NAMEENDDT"].max())

    print("\nMerging monthly data with stocknames...")
    merged = attach_stocknames_info(monthly, stocknames)

    print("\nMerged shape:", merged.shape)

    print("\nMatched SHRCD coverage:")
    print(merged["SHRCD"].notna().mean())

    print("\nMonthly-row SHRCD counts after merge:")
    print(merged["SHRCD"].value_counts(dropna=False).sort_index())

    common_stock = merged["SHRCD"].isin([10, 11])

    print("\nCommon stock monthly rows, SHRCD 10 or 11:")
    print(common_stock.sum())

    print("\nCommon stock monthly row percentage:")
    print(common_stock.mean())

    print("\nSample merged rows:")
    print(
        merged[
            [
                "KYPERMNO",
                "date",
                "ret",
                "price",
                "SHRCD",
                "EXCHCD",
                "TICKER",
                "COMNAM",
                "NAMEDT",
                "NAMEENDDT",
            ]
        ].head(20)
    )

if __name__ == "__main__":
    main()