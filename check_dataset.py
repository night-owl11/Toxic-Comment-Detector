from pathlib import Path
import pandas as pd

path = Path(__file__).resolve().parent / "train.csv"
if not path.exists():
    raise FileNotFoundError("Put train.csv in the project root folder.")

df = pd.read_csv(path)
print("Rows:", len(df))
print("Columns:", df.columns.tolist())
print("\nToxic label counts:")
print(df["toxic"].value_counts(dropna=False))
print("\nMissing comment texts:", df["comment_text"].isna().sum())
print("\nSample:")
print(df[["comment_text", "toxic"]].head(3).to_string(index=False))
