import pandas as pd

file_path = "train.csv" # Change to your actual file name

print("--- Checking for Null Bytes / Binary Data ---")
with open(file_path, "rb") as f:
    content = f.read(2048) # Read first 2KB
    if b"\x00" in content:
        print("ALERT: Null bytes found at the beginning of the file!")
    else:
        print("No null bytes found in header.")

print("\n--- Testing CSV Read ---")
try:
    df = pd.read_csv(file_path, encoding='utf-8')
    print("Successfully read CSV!")
    print(f"Total Rows: {df.shape[0]}, Total Columns: {df.shape[1]}")
    print("\nColumns:", list(df.columns))
    print("\nFirst 3 rows:")
    print(df.head(3))
except UnicodeDecodeError:
    print("Encoding error detected! Try opening with encoding='latin1' or 'utf-16'.")
except Exception as e:
    print(f"Parsing Error: {e}")