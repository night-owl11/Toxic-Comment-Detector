import pandas as pd

print("Loading a subset of train.csv...")
df = pd.read_csv("train.csv", nrows=10000)

df.to_csv("train_small.csv", index=False)
print("Done! Created 'train_small.csv' with 10,000 rows.")