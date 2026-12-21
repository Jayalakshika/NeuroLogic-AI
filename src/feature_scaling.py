
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Load training and testing data
X_train = pd.read_csv("data/processed/X_train.csv")
X_test = pd.read_csv("data/processed/X_test.csv")

# Initialize scaler
scaler = StandardScaler()

# Fit only on training data
X_train_scaled = scaler.fit_transform(X_train)

# Transform testing data
X_test_scaled = scaler.transform(X_test)

# Convert into DataFrames
X_train_scaled = pd.DataFrame(
    X_train_scaled, columns=X_train.columns
)

X_test_scaled = pd.DataFrame(
    X_test_scaled, columns=X_test.columns
)

# Save scaled data
X_train_scaled.to_csv(
    "data/processed/X_train_scaled.csv", index=False
)

X_test_scaled.to_csv(
    "data/processed/X_test_scaled.csv", index=False
)

print("FEATURE SCALING COMPLETED!")
print("Training shape:", X_train_scaled.shape)
print("Testing shape:", X_test_scaled.shape)
print("\nScaled files saved successfully!")
