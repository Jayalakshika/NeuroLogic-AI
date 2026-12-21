
from ucimlrepo import fetch_ucirepo
import pandas as pd
from pathlib import Path

print("Downloading Diabetes Dataset...")

# Fetch dataset from UCI
dataset = fetch_ucirepo(id=891)

# Separate features and target
X = dataset.data.features
y = dataset.data.targets

# Combine dataset
df = pd.concat([X, y], axis=1)

# Create output folder
output_path = Path(__file__).resolve().parents[1] / "data" / "raw"
output_path.mkdir(parents=True, exist_ok=True)

# Save CSV
file_path = output_path / "diabetes_dataset.csv"
df.to_csv(file_path, index=False)

print("\nDataset Downloaded Successfully!")
print("Dataset Shape:", df.shape)
print("\nFirst 5 Records:")
print(df.head())

print("\nTarget Distribution:")
print(df["Diabetes_binary"].value_counts())

print("\nSaved Location:", file_path)
