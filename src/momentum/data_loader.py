from pathlib import Path

import pandas as pd
import numpy as np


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

def create_listing_date_series(stocknames: pd.DataFrame) -> pd.Series:
    """
    Return each security's first observed CRSP trading month.

    Index: asset_id (string PERMNO)
    Values: first trading date (ST_DATE)
    """
    dates = stocknames[["PERMNO", "ST_DATE"]].copy()

    dates["ST_DATE"] = pd.to_datetime(
        dates["ST_DATE"], errors="coerce"
    )

    dates = dates.dropna(subset=["PERMNO", "ST_DATE"])
    dates["asset_id"] = dates["PERMNO"].astype("int64").astype(str)

    listing_dates = (
        dates.groupby("asset_id")["ST_DATE"]
        .min()
        .rename("first_trading_date")
    )

    return listing_dates


def calculate_stock_age_months(
    listing_dates: pd.Series,
    formation_date: pd.Timestamp,
    asset_ids: pd.Index,
) -> pd.Series:
    """
    Calculate months since first observed CRSP trading date.

    Age is measured at the portfolio formation date.
    Missing dates and negative ages remain missing.
    """
    starts = pd.to_datetime(
        listing_dates.reindex(asset_ids),
        errors="coerce",
    )

    formation_date = pd.Timestamp(formation_date)

    ages = (
        (formation_date.year - starts.dt.year) * 12
        + formation_date.month
        - starts.dt.month
    )

    ages = ages.where(ages >= 0).astype("Int64")

    return ages.rename("age_months")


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

def load_delisting_data(path: str | Path) -> pd.DataFrame:
    """Load legacy CRSP monthly delisting records."""
    path = Path(path)

    if path.suffix.lower() == ".parquet":
        events = pd.read_parquet(path)
    elif path.suffix.lower() == ".csv":
        events = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported delisting file: {path}")

    events = events.copy()
    events.columns = events.columns.str.upper()

    required = {"KYPERMNO", "MDLSTDT", "MDLSTCD", "MDLRET"}
    missing = required - set(events.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    events["KYPERMNO"] = pd.to_numeric(
        events["KYPERMNO"], errors="raise"
    ).astype("Int64")

    events["MDLSTCD"] = pd.to_numeric(
        events["MDLSTCD"], errors="coerce"
    )

    events["MDLRET"] = pd.to_numeric(
        events["MDLRET"], errors="coerce"
    )

    events["delist_month"] = pd.to_datetime(
        events["MDLSTDT"], errors="coerce"
    ).dt.to_period("M")

    if events["KYPERMNO"].duplicated().any():
        raise ValueError("Multiple delisting records per PERMNO")

    return events


def apply_delisting_returns(
    monthly: pd.DataFrame,
    delisting: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:

    adjusted = monthly.copy()
    lookup = delisting.set_index("KYPERMNO")

    # Match each monthly observation to its security's terminal record.
    ids = pd.to_numeric(
        adjusted["KYPERMNO"], errors="raise"
    ).astype("Int64")

    event_month = ids.map(lookup["delist_month"])
    event_code = ids.map(lookup["MDLSTCD"])
    event_return = ids.map(lookup["MDLRET"])

    # Only use a valid MDLRET in the actual non-active terminal month.
    is_terminal_month = (
        adjusted["date"].dt.to_period("M").eq(event_month)
        & event_code.ne(100).fillna(False)
    )

    replace = is_terminal_month & event_return.notna()

    # Preserve original returns for comparison.
    adjusted["ret_original"] = adjusted["ret"]
    adjusted.loc[replace, "ret"] = event_return.loc[replace]

    audit = {
        "terminal_month_rows": int(is_terminal_month.sum()),
        "replaced": int(replace.sum()),
        "filled_missing": int(
            (replace & adjusted["ret_original"].isna()).sum()
        ),
        "replaced_existing": int(
            (replace & adjusted["ret_original"].notna()).sum()
        ),
        "without_mdlret": int(
            (is_terminal_month & event_return.isna()).sum()
        ),
    }

    return adjusted, audit