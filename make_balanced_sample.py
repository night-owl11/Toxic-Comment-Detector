import pandas as pd

print("Loading full dataset...")
df = pd.read_csv("train.csv")

# Separate toxic and non-toxic comments
toxic_df = df[df['toxic'] == 1]
non_toxic_df = df[df['toxic'] == 0]

print(f"Full dataset available -> Toxic: {len(toxic_df)}, Non-toxic: {len(non_toxic_df)}")

# Take a balanced sample: e.g., 2,500 toxic and 2,500 non-toxic (5,000 total)
sample_toxic = toxic_df.sample(n=min(10000, len(toxic_df)), random_state=42)
sample_non_toxic = non_toxic_df.sample(n=10000, random_state=42)

# Combine and shuffle
balanced_df = pd.concat([sample_toxic, sample_non_toxic]).sample(frac=1, random_state=42)

# Save as train_small.csv
balanced_df.to_csv("train_small.csv", index=False)
print(f"Done! Created balanced 'train_small.csv' with {len(balanced_df)} rows (50/50 split).")