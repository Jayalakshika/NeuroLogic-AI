
import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

# Load original dataset
df = pd.read_csv("data/raw/diabetes_dataset.csv")

print("Starting preprocessing...")

# Separate features and target
X = df.drop("Diabetes_binary", axis=1)
y = df["Diabetes_binary"]

# Stratified train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Create processed folder
output = Path("data/processed")
output.mkdir(parents=True, exist_ok=True)

# Save training and testing datasets
X_train.to_csv(output / "X_train.csv", index=False)
X_test.to_csv(output / "X_test.csv", index=False)

y_train.to_csv(output / "y_train.csv", index=False)
y_test.to_csv(output / "y_test.csv", index=False)

print("\nPREPROCESSING COMPLETED!")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining target distribution:")
print(y_train.value_counts(normalize=True))

print("\nTesting target distribution:")
print(y_test.value_counts(normalize=True))

print("\nFiles saved in data/processed/")
