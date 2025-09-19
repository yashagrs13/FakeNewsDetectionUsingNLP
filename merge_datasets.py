# merge_datasets.py

import pandas as pd
import os

# Load datasets
fake_df = pd.read_csv('data/Fake.csv')
true_df = pd.read_csv('data/True.csv')

# Add labels
fake_df['label'] = 0  # 0 = Fake
true_df['label'] = 1  # 1 = Real

# Combine them
combined_df = pd.concat([fake_df, true_df], ignore_index=True)

# Shuffle the dataset
combined_df = combined_df.sample(frac=1).reset_index(drop=True)

# Save the merged file
os.makedirs('data', exist_ok=True)
combined_df.to_csv('data/fake_or_real_news.csv', index=False)

print("Merged dataset saved as data/fake_or_real_news.csv")
