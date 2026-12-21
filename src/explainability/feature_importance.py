
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

print("Starting Feature Importance Analysis...")

# Load trained model
model = joblib.load("models/best_random_forest.pkl")

# Load feature names
X_train = pd.read_csv("data/processed/X_train.csv")

# Extract feature importance
importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP 10 IMPORTANT FEATURES")
print(importance.head(10).to_string(index=False))

# Save results
output = Path("results/feature_importance")
output.mkdir(parents=True, exist_ok=True)

importance.to_csv(
    output / "feature_importance.csv",
    index=False
)

# Create visualization
plt.figure(figsize=(10, 7))

top_features = importance.head(10)

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Importance Score")
plt.ylabel("Health Features")
plt.title("Top 10 Feature Importance - Random Forest")
plt.gca().invert_yaxis()

plt.tight_layout()
plt.savefig(output / "feature_importance.png")
plt.close()

print("\nFEATURE IMPORTANCE ANALYSIS COMPLETED!")
print("Results saved successfully!")
