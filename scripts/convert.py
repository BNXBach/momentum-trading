from pathlib import Path
import pandas as pd

RAW_PATH = Path("data/raw/projet_bach-development-21428.csv")
OUT_PATH = Path("data/processed/projet_bach-development-21428.parquet")

def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    print(f"Reading {RAW_PATH}...")
    df = pd.read_csv(RAW_PATH)

    print("Data shape:", df.shape)
    print("Columns:", list(df.columns))

    print(f"Writing {OUT_PATH}...")
    df.to_parquet(OUT_PATH, index=False)

    print("Done.")

if __name__ == "__main__":
    main()