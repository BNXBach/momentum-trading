from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = [
    "KYPERMNO",
    "MCALDT",
    "MRET",
    "MRETX",
    "MPRC",
    "MTCAP",
    "MVOL",
    "MBID",
    "MASK",
    "MSPREAD",
]


def load_monthly_data(path: str | Path) -> pd.DataFrame:
    """
    Load CRSP-style monthly stock data from CSV or Parquet.
    """
    path = Path(path)

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    elif path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")

    return clean_monthly_data(df)


def clean_monthly_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic cleaning for monthly stock-level data.
    """
    df = df.copy()

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["date"] = pd.to_datetime(df["MCALDT"])
    df["asset_id"] = df["KYPERMNO"].astype(str)

    df["ret"] = pd.to_numeric(df["MRET"], errors="coerce")
    df["ret_ex_div"] = pd.to_numeric(df["MRETX"], errors="coerce")

    df["price"] = pd.to_numeric(df["MPRC"], errors="coerce").abs()
    df["market_cap"] = pd.to_numeric(df["MTCAP"], errors="coerce")
    df["volume"] = pd.to_numeric(df["MVOL"], errors="coerce")

    df["bid"] = pd.to_numeric(df["MBID"], errors="coerce")
    df["ask"] = pd.to_numeric(df["MASK"], errors="coerce")
    df["spread"] = pd.to_numeric(df["MSPREAD"], errors="coerce")

    df = df.sort_values(["asset_id", "date"])

    return df


def create_return_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert long stock-month data into a date x asset return matrix.
    """
    returns = df.pivot_table(
        index="date",
        columns="asset_id",
        values="ret",
        aggfunc="last",
    )

    returns = returns.sort_index()

    return returns


def create_value_matrix(
    df: pd.DataFrame,
    value_col: str,
    aggfunc: str = "last",
) -> pd.DataFrame:
    """
    Convert long stock-month data into a date x asset matrix for any variable.

    Example:
        price_matrix = create_value_matrix(df, "price")
        market_cap_matrix = create_value_matrix(df, "market_cap")
        volume_matrix = create_value_matrix(df, "volume")
    """
    matrix = df.pivot_table(
        index="date",
        columns="asset_id",
        values=value_col,
        aggfunc=aggfunc,
    )

    matrix = matrix.sort_index()

    return matrix


def load_stocknames(path: str | Path) -> pd.DataFrame:
    """
    Load CRSP-style STOCKNAMES table.

    Expected important columns:
        PERMNO
        NAMEDT
        NAMEENDDT
        SHRCD
        EXCHCD
        TICKER
        COMNAM
    """
    path = Path(path)

    if path.suffix.lower() == ".csv":
        stocknames = pd.read_csv(path)
    elif path.suffix.lower() == ".parquet":
        stocknames = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")

    stocknames = stocknames.copy()

    required_columns = [
        "PERMNO",
        "NAMEDT",
        "NAMEENDDT",
        "SHRCD",
        "EXCHCD",
        "TICKER",
        "COMNAM",
    ]

    missing = [col for col in required_columns if col not in stocknames.columns]
    if missing:
        raise ValueError(f"Missing required STOCKNAMES columns: {missing}")

    stocknames["PERMNO"] = pd.to_numeric(stocknames["PERMNO"], errors="coerce")
    stocknames["SHRCD"] = pd.to_numeric(stocknames["SHRCD"], errors="coerce")
    stocknames["EXCHCD"] = pd.to_numeric(stocknames["EXCHCD"], errors="coerce")

    stocknames["NAMEDT"] = pd.to_datetime(stocknames["NAMEDT"])
    stocknames["NAMEENDDT"] = pd.to_datetime(stocknames["NAMEENDDT"])

    return stocknames


def attach_stocknames_info(
    monthly: pd.DataFrame,
    stocknames: pd.DataFrame,
) -> pd.DataFrame:
    """
    Attach historical STOCKNAMES information to each monthly stock row.

    For each monthly row, match:
        KYPERMNO == PERMNO
        NAMEDT <= date <= NAMEENDDT

    This gives each monthly row its historical SHRCD and EXCHCD.
    """
    monthly = monthly.copy()
    stocknames = stocknames.copy()

    monthly["PERMNO"] = pd.to_numeric(monthly["KYPERMNO"], errors="coerce")

    stocknames = stocknames[
        [
            "PERMNO",
            "NAMEDT",
            "NAMEENDDT",
            "SHRCD",
            "EXCHCD",
            "TICKER",
            "COMNAM",
        ]
    ].copy()

    monthly = monthly.sort_values(["date", "PERMNO"])
    stocknames = stocknames.sort_values(["NAMEDT", "PERMNO"])

    merged = pd.merge_asof(
        monthly,
        stocknames,
        left_on="date",
        right_on="NAMEDT",
        by="PERMNO",
        direction="backward",
    )

    valid_name_period = merged["date"] <= merged["NAMEENDDT"]

    cols_to_clear = ["NAMEDT", "NAMEENDDT", "SHRCD", "EXCHCD", "TICKER", "COMNAM"]
    merged.loc[~valid_name_period, cols_to_clear] = pd.NA

    merged["share_code"] = merged["SHRCD"]
    merged["exchange_code"] = merged["EXCHCD"]
    merged["ticker"] = merged["TICKER"]
    merged["company_name"] = merged["COMNAM"]

    return merged