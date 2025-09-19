import pandas as pd
import os

# Folder with additional CSVs
folder_path = 'data/extra/'

# Load the base dataset
base_df = pd.read_csv('data/fake_or_real_news.csv')

# Load and merge all CSVs from the folder
for filename in os.listdir(folder_path):
    if filename.endswith('.csv'):
        print(f"🔄 Merging: {filename}")
        file_path = os.path.join(folder_path, filename)
        new_df = pd.read_csv(file_path)

        # Standardize column names
        if 'title' in new_df.columns and 'text' in new_df.columns:
            new_df = new_df[['text', 'label']]
        if new_df['label'].dtype == object:
            new_df['label'] = new_df['label'].map({'FAKE': 0, 'REAL': 1})

        base_df = pd.concat([base_df, new_df], ignore_index=True)

# Drop duplicates and empty entries
base_df = base_df.drop_duplicates()
base_df = base_df.dropna(subset=['text', 'label'])
base_df = base_df[base_df['text'].str.strip() != '']

# Save final merged dataset
base_df.to_csv('data/fake_or_real_news.csv', index=False)
print("✅ All CSVs merged and saved to data/fake_or_real_news.csv")
