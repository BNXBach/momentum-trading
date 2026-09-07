from pathlib import Path

from momentum.data_loader import load_monthly_data, create_return_matrix


DATA_PATH = Path("data/processed/projet_bach-development-20618.parquet")


def main() -> None:
    df = load_monthly_data(DATA_PATH)

    print("Long data shape:", df.shape)
    print("Date range:", df["date"].min(), "to", df["date"].max())
    print("Number of assets:", df["asset_id"].nunique())
    print("\nColumns:")
    print(df.columns.tolist())

    print("\nMissing returns:")
    print(df["ret"].isna().mean())

    returns = create_return_matrix(df)

    print("\nReturn matrix shape:", returns.shape)
    print("Return matrix date range:", returns.index.min(), "to", returns.index.max())
    print("Average assets per month:", returns.notna().sum(axis=1).mean())


if __name__ == "__main__":
    main()