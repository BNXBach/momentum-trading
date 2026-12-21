from pathlib import Path
import pandas as pd
from momentum.data_loader import (
    load_delisting_data,
    apply_delisting_returns,
)

MONTHLY_PATH = Path("data/processed/projet_bach-development-20618.parquet")
DELIST_PATH = Path("data/processed/projet_bach-development-21428.parquet")

# Adjust DELIST_PATH to your actual filename.

monthly = pd.read_parquet(
    MONTHLY_PATH,
    columns=["KYPERMNO", "MCALDT", "MRET", "SOURCE_FILE_NAME"],
)

delist = load_delisting_data(DELIST_PATH)


print("\nDelisting loader verification:")
print("Total records:", len(delist))
print("Unique stocks:", delist["KYPERMNO"].nunique())
print("Missing stock IDs:", delist["KYPERMNO"].isna().sum())
print("Missing delisting months:", delist["delist_month"].isna().sum())
print("Active securities:", (delist["MDLSTCD"] == 100).sum())
print("Available MDLRET:", delist["MDLRET"].notna().sum())



# Match by stock ID and calendar month
monthly["month"] = pd.to_datetime(monthly["MCALDT"]).dt.to_period("M")
delist["month"] = delist["delist_month"]

monthly["MRET"] = pd.to_numeric(monthly["MRET"], errors="coerce")
delist["MDLRET"] = pd.to_numeric(delist["MDLRET"], errors="coerce")

monthly = monthly.drop_duplicates(
    ["KYPERMNO", "month"], keep="last"
)

matched = delist.merge(
    monthly[["KYPERMNO", "month", "MRET"]],
    on=["KYPERMNO", "month"],
    how="left",
    indicator=True,
)


print("\nReturn availability:")
print(
    pd.crosstab(
        matched["MRET"].notna(),
        matched["MDLRET"].notna(),
        rownames=["MRET available"],
        colnames=["MDLRET available"],
        margins=True,
    )
)

print("\nDelisting code distribution:")
print(
    delist["MDLSTCD"]
    .value_counts(dropna=False)
    .head(20)
)

print("\nActive securities (code 100):")
print((delist["MDLSTCD"] == 100).sum())

print("\nValid MDLRET by delisting code:")
print(
    delist.groupby("MDLSTCD")["MDLRET"]
    .agg(
        count="count",
        mean="mean",
        median="median",
    )
    .sort_values("count", ascending=False)
    .head(15)
)



print("Monthly source files:")
print(monthly["SOURCE_FILE_NAME"].value_counts().head())

print("\nDelisting source files:")
print(delist["SOURCE_FILE_NAME"].value_counts().head())

print("\nTotal delisting events:", len(delist))
print("Events matching a monthly row:",
      (matched["_merge"] == "both").sum())

print("Events with both MRET and MDLRET:",
      (matched["MRET"].notna() & matched["MDLRET"].notna()).sum())

print("\nMissing-return codes in MDLRET:")
print(delist["MDLRET"].isin([-55, -66, -88, -99]).sum())

print("\nExample delisting observations:")
print(
    matched[
        ["KYPERMNO", "month", "MRET", "MDLRET", "MDLSTCD"]
    ].head(15)
)



matched["return_case"] = "Neither"

matched.loc[
    matched["MRET"].isna() & matched["MDLRET"].notna(),
    "return_case",
] = "MDLRET only"

matched.loc[
    matched["MRET"].notna() & matched["MDLRET"].isna(),
    "return_case",
] = "MRET only"

matched.loc[
    matched["MRET"].notna() & matched["MDLRET"].notna(),
    "return_case",
] = "Both"

print(
    pd.crosstab(
        matched["MDLSTCD"],
        matched["return_case"],
    ).sort_index().to_string()
)


monthly_test = monthly.rename(
    columns={"MCALDT": "date", "MRET": "ret"}
).copy()

monthly_test["date"] = pd.to_datetime(monthly_test["date"])

adjusted, audit = apply_delisting_returns(
    monthly_test, delist
)

print("\nDelisting adjustment verification:")
print(audit)





